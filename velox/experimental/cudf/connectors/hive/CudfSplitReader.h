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
#include "velox/experimental/cudf/connectors/hive/CudfReader.h"
#include "velox/experimental/cudf/exec/NvtxHelper.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"

#include "velox/common/io/IoStatistics.h"
#include "velox/common/io/Options.h"
#include "velox/connectors/Connector.h"
#include "velox/connectors/hive/FileHandle.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/type/Filter.h"
#include "velox/type/Type.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;

/// Normalizes decimal columns, recursively, to their logical Velox types.
/// columnTypes must describe every column after numPrependedColumns, which
/// are left unchanged. Casts and buffer releases use the supplied stream.
std::unique_ptr<cudf::table> castDecimalColumnsToVeloxTypes(
    std::unique_ptr<cudf::table>&& table,
    std::span<const TypePtr> columnTypes,
    size_t numPrependedColumns,
    cuda::stream_ref stream,
    cudf::memory_resources mr);

/// Returns the type a TIMESTAMP constant takes to match the split reader's
/// timestamp columns: the session's timestamp type setting, or the connector's
/// when the session sets none. Unsupported units are rejected by the config.
cudf::type_id constantTimestampType(
    const CudfHiveConfig& config,
    const config::ConfigBase* session);

/// Reads a split through the reader of its file format, as
/// connector::FileSplitReader does on the CPU. Owns the split's data source,
/// and normalizes the decimal and timestamp types of what the reader returns.
class CudfSplitReader : public NvtxHelper {
 public:
  /// @param scanFilterAst AST of 'subfieldFilters' in Velox types, with
  /// timestamps at the session's unit. Null when there are no filters.
  /// @param subfieldFilters Subfield filters of the scan.
  /// @param tableRowType Row type of the table the subfield filters run on.
  CudfSplitReader(
      std::shared_ptr<CudfHiveConnectorSplit> split,
      std::shared_ptr<const ::facebook::velox::connector::hive::HiveTableHandle>
          tableHandle,
      const RowTypePtr& outputType,
      const std::vector<std::string>& readColumnNames,
      FileHandleFactory* fileHandleFactory,
      folly::Executor* executor,
      const ConnectorQueryCtx* connectorQueryCtx,
      const std::shared_ptr<CudfHiveConfig>& cudfHiveConfig,
      const std::shared_ptr<io::IoStatistics>& ioStatistics,
      const std::shared_ptr<IoStats>& ioStats,
      std::shared_ptr<const FilterAst> scanFilterAst,
      std::shared_ptr<const common::SubfieldFilters> subfieldFilters,
      RowTypePtr tableRowType);

  virtual ~CudfSplitReader();

  /// Opens the reader of the split's file format, rebuilds the subfield
  /// filter against the file's decimal and timestamp types, and creates the
  /// row reader. Returns early without updating runtime statistics when the
  /// split is empty.
  /// @param runtimeStats Reference to the DataSource's runtime statistics
  void prepareSplit(dwio::common::RuntimeStats& runtimeStats);

  /// Returns whether the split is empty because its missing data file is
  /// ignored.
  bool emptySplit() const {
    return emptySplit_;
  }

  /// Read the next raw cudf table chunk. Returns nullopt when done.
  virtual std::optional<TableChunk> next(uint64_t size);

  /// Rebinds the query context of a reader prepared in the background to the
  /// context owned by the driver that reads it. Must be called before reading
  /// from a reader that outlives the context it was prepared with.
  void setConnectorQueryCtx(const ConnectorQueryCtx* connectorQueryCtx);

  /// Start the reads of the next batch without waiting for them. Does nothing
  /// when they are already in flight or complete, or no row reader exists.
  void startColumnChunkFetch();

  /// Get the stream.
  cuda::stream_ref stream() const {
    return stream_;
  }

  /// Releases the readers and the data source, after waiting for any pending
  /// reads.
  virtual void resetSplit();

 protected:
  // Returns the connector config the reader was built with.
  const CudfHiveConfig& cudfHiveConfig() const {
    return *cudfHiveConfig_;
  }

  // Performs split-specific setup after the file's metadata is loaded.
  virtual void prepareSplitInternal(dwio::common::RuntimeStats& runtimeStats);

  // Returns whether the split is skipped.
  virtual bool isSplitSkipped() const;

  // Return the split-specific filter to push down to the cuDF reader.
  virtual cudf::ast::expression const* pushdownFilter() const {
    return pushdownFilter_ ? &pushdownFilter_->tree.back() : nullptr;
  }

  // Determine the memory resources for the cuDF reader.
  virtual cudf::memory_resources determineCudfMemoryResource() const;

  // Read the next table chunk from the row reader. Returns nullopt when no
  // more data. All read decimals, including nested,filter-only and
  // equality-delete key columns, have their logical Velox scale and storage
  // width (DECIMAL64 for short decimals, DECIMAL128 for long decimals) before
  // deferred filters or equality deletes consume the table. A prepended
  // row-index column is not part of the logical read schema.
  virtual std::optional<TableChunk> readNextChunk();

  // Setup the cuDF data source. Marks the split empty when its missing data
  // file is ignored.
  void setupCudfDataSource();

  // Returns whether the session ignores missing files.
  bool ignoreMissingFiles() const;

  // Marks the split empty after an ignored missing data file, dropping its
  // data source and reader.
  void markSplitEmpty();

  // Create the row reader over `readColumnNames_` and the pushdown filter.
  void createRowReader();

  // Returns the file's top-level column names.
  const std::unordered_set<std::string>& fileColumnNames() const;

  // Return the whole filter over the read table, in Velox types. Null when
  // there are no subfield filters.
  const cudf::ast::expression* logicalFilter() const {
    return logicalFilter_ ? &logicalFilter_->tree.back() : nullptr;
  }

  // Return whether the pushdown filter was built for the current split.
  bool hasSplitSpecificPushdownFilter() const {
    return pushdownFilter_ != scanFilterAst_;
  }

  std::shared_ptr<CudfHiveConnectorSplit> split_;
  std::shared_ptr<const ::facebook::velox::connector::hive::HiveTableHandle>
      tableHandle_;
  const RowTypePtr outputType_;
  std::vector<std::string> readColumnNames_;
  // Logical types aligned with readColumnNames_, including hidden read columns.
  std::vector<TypePtr> readColumnTypes_;

  FileHandleFactory* fileHandleFactory_;
  folly::Executor* executor_;
  const ConnectorQueryCtx* connectorQueryCtx_;

  std::shared_ptr<io::IoStatistics> ioStatistics_;
  std::shared_ptr<IoStats> ioStats_;

  // Subfield filters of the scan, shared with the data source.
  const std::shared_ptr<const common::SubfieldFilters> subfieldFilters_;

  cuda::stream_ref stream_{cudaStream_t{cudaStreamDefault}};

  // Whether to prepend a row index column to the output.
  bool prependRowIndex_{false};

  // Tracks the absolute row range covered by the split, from the reader.
  std::size_t baseReadOffset_{0};
  std::size_t splitRowCount_{0};

  // The session's timestamp type, which callers see timestamps as.
  const cudf::data_type sessionTimestampType_;

 private:
  // Open the data source and the reader of the split's file format. Marks
  // the split empty when its missing data file is ignored.
  void createReader();

  // Rebuild the subfield filter against the file's timestamp units and
  // decimal storage types when it filters such a column.
  void setupSplitFilters();

  std::shared_ptr<CudfHiveConfig> cudfHiveConfig_;
  memory::MemoryPool* pool_;

  std::shared_ptr<cudf::io::datasource> dataSource_;

  // Row type of the table the subfield filters run on. It holds the read
  // columns, then the partition keys.
  const RowTypePtr tableRowType_;

  // Scan-level AST of the subfield filters, shared with the data source.
  const std::shared_ptr<const FilterAst> scanFilterAst_;

  // Filter the row reader applies, in the file's types. It is the same as
  // 'scanFilterAst_' unless rebuilt for the split.
  std::shared_ptr<const FilterAst> pushdownFilter_;

  // Whole filter over the read table, in Velox types. It is
  // 'scanFilterAst_' unless rebuilt for the split's timestamp units.
  std::shared_ptr<const FilterAst> logicalFilter_;

  // Type the row reader reads timestamps as, EMPTY for each column's own
  // unit, when a filter must compare them at the file's units. next() casts
  // them to the session type after filtering.
  std::optional<cudf::data_type> timestampReadType_;

  // cuDF reader of the split's file format, and the row reader it creates.
  std::unique_ptr<CudfReader> baseReader_;
  std::unique_ptr<CudfRowReader> baseRowReader_;

  dwio::common::ReaderOptions baseReaderOpts_;

  // Set when an ignored missing data file leaves nothing to read.
  bool emptySplit_{false};

  struct TotalScanTimeCallbackData {
    // SteadyTime reading in microseconds when the chunk read started.
    uint64_t startTimeUs;
    std::shared_ptr<io::IoStatistics> ioStatistics;
  };

  static void totalScanTimeCalculator(void* userData);
};

} // namespace facebook::velox::cudf_velox::connector::hive
