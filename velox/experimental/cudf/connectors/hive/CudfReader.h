/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnectorSplit.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"

#include "velox/common/config/Config.h"
#include "velox/type/Type.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// A table chunk and its row count.
struct TableChunk {
  std::unique_ptr<cudf::table> table;
  vector_size_t numRows{0};
};

/// Settings of a row reader.
struct CudfRowReaderOptions {
  /// Top-level file columns to read, in output order. Not empty.
  std::vector<std::string> columnNames;

  /// Filter to push down, or null. Must stay alive until the last call to
  /// next() or startFetch().
  const cudf::ast::expression* filter{nullptr};

  /// Whether to prepend a UINT64 column of absolute file row positions.
  bool prependRowIndex{false};

  /// Type to return timestamp columns as. EMPTY keeps each column's unit.
  cudf::data_type timestampType;

  /// Stream to read and decode on.
  cuda::stream_ref stream;

  /// Resources to allocate the returned tables and temporary buffers from.
  cudf::memory_resources mr;
};

/// Reads the rows of a split's file range, in batches.
class CudfRowReader {
 public:
  /// Waits for any reads in flight before releasing their buffers.
  virtual ~CudfRowReader() = default;

  /// Starts the reads of the next batch without waiting for them. Does
  /// nothing when they are in flight or complete, or no batch is left.
  virtual void startFetch() = 0;

  /// Returns the next batch, or std::nullopt when the split has no rows left.
  /// Timestamps have the type the options ask for. Other columns keep the
  /// types the file stores them as, so a decimal keeps its storage width.
  virtual std::optional<TableChunk> next() = 0;
};

/// How a reader returns a file's timestamp columns when a filter compares them.
struct TimestampReadTypes {
  /// Type to read every timestamp column as. EMPTY keeps each column's unit.
  cudf::data_type readType;

  /// Unit of each top-level timestamp column as read, by the name
  /// fileColumnNames() gives it.
  SubfieldFilterTimestampTypes columnTypes;
};

/// Reads the metadata of a split's file and creates its row reader. One
/// implementation per file format, as dwio::common::Reader on the CPU.
class CudfReader {
 public:
  virtual ~CudfReader() = default;

  /// Returns the file's top-level column names, lower-cased when the session
  /// reads file column names as lower case.
  virtual const std::unordered_set<std::string>& fileColumnNames() const = 0;

  /// Returns the absolute file row the split starts at.
  virtual std::size_t splitStartRow() const = 0;

  /// Returns the number of file rows the split covers, before filtering.
  virtual std::size_t splitRowCount() const = 0;

  /// Returns the storage type of each top-level decimal column of
  /// 'filterType' that the file stores, as a filter on it must compare.
  /// Called before createRowReader().
  virtual SubfieldFilterDecimalTypes decimalTypes(
      const RowTypePtr& filterType) const = 0;

  /// Returns how the file's timestamps are read when a filter compares them,
  /// given that callers see them as 'sessionType'. Called before
  /// createRowReader().
  virtual TimestampReadTypes timestampReadTypes(
      cudf::type_id sessionType) const = 0;

  /// Creates the reader of the split's rows. Called at most once.
  virtual std::unique_ptr<CudfRowReader> createRowReader(
      const CudfRowReaderOptions& options) = 0;
};

/// Reads the metadata of 'split's file from 'dataSource' with the reader of
/// the split's file format. 'sessionProperties' override 'cudfHiveConfig' and
/// are read only while the reader is created.
std::unique_ptr<CudfReader> createCudfReader(
    const CudfHiveConnectorSplit& split,
    std::shared_ptr<cudf::io::datasource> dataSource,
    const CudfHiveConfig& cudfHiveConfig,
    const config::ConfigBase* sessionProperties);

} // namespace facebook::velox::cudf_velox::connector::hive
