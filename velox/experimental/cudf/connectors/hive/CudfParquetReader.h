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

#include "velox/experimental/cudf/connectors/hive/CudfReader.h"

#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>

#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// Reads the footer of a split's Parquet file and creates the reader of its
/// rows, which reads them with cuDF's hybrid scan reader.
class CudfParquetReader final : public CudfReader {
 public:
  /// Reads the footer of 'split's file from 'dataSource'.
  CudfParquetReader(
      const CudfHiveConnectorSplit& split,
      std::shared_ptr<cudf::io::datasource> dataSource,
      const CudfHiveConfig& cudfHiveConfig,
      const config::ConfigBase* sessionProperties);

  const std::unordered_set<std::string>& fileColumnNames() const override {
    return fileColumnNames_;
  }

  std::size_t splitStartRow() const override {
    return splitStartRow_;
  }

  std::size_t splitRowCount() const override {
    return splitRowCount_;
  }

  SubfieldFilterDecimalTypes decimalTypes(
      const RowTypePtr& filterType) const override;

  TimestampReadTypes timestampReadTypes(
      cudf::type_id sessionType) const override;

  /// Hands the footer over to the row reader.
  std::unique_ptr<CudfRowReader> createRowReader(
      const CudfRowReaderOptions& options) override;

 private:
  // Cache the column names and the split row range from the Parquet footer.
  void cacheSchemaFromMetadata(const CudfHiveConnectorSplit& split);

  // Returns the footer schema. Fails once the row reader took the footer.
  const std::vector<cudf::io::parquet::SchemaElement>& schema() const;

  // Setup the cuDF reader options that do not depend on the row reader.
  void setupReaderOptions(
      const CudfHiveConnectorSplit& split,
      const CudfHiveConfig& cudfHiveConfig,
      const config::ConfigBase* sessionProperties);

  const std::shared_ptr<cudf::io::datasource> dataSource_;
  const std::string filePath_;

  // Parquet metadata(s) for the current split(s), until the row reader takes
  // them.
  std::vector<cudf::io::parquet::FileMetaData> fileMetaDatas_;

  // Whether Parquet column names are matched case-insensitively.
  bool caseInsensitiveColumnNames_{false};

  // Top-level column names in file order, lower-cased when names match
  // case-insensitively.
  std::vector<std::string> columnNames_;

  // Same names as 'columnNames_', for membership checks.
  std::unordered_set<std::string> fileColumnNames_;

  // The absolute row range covered by the split.
  std::size_t splitStartRow_{0};
  std::size_t splitRowCount_{0};

  // Reader options without the projection, filter, row index and timestamp
  // type.
  cudf::io::parquet_reader_options readerOptions_;

  // Chunk and pass read limits resolved from the session.
  std::size_t chunkReadLimit_{0};
  std::size_t passReadLimit_{0};
  bool serializeIoRequests_{false};
};

} // namespace facebook::velox::cudf_velox::connector::hive
