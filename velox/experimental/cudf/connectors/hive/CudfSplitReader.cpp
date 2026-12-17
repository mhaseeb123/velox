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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/BufferedInputDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReader.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"

#include "velox/common/caching/CacheTTLController.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/common/BufferedInputBuilder.h"
#include "velox/connectors/hive/FileHandle.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/connectors/hive/HiveDataSource.h"
#include "velox/connectors/hive/TableHandle.h"
#ifdef VELOX_ENABLE_ABFS
#include "velox/connectors/hive/storage_adapters/abfs/AbfsUtil.h"
#endif

#include <cudf/column/column.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/types.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda_runtime.h>
#include <nvtx3/nvtx3.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <span>
#include <system_error>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;
using namespace facebook::velox::connector::hive;

namespace {

// Checks whether the `path` uses an ABFS scheme
bool isAbfsPath([[maybe_unused]] const std::string_view path) {
#ifdef VELOX_ENABLE_ABFS
  return ::facebook::velox::filesystems::isAbfsFile(path);
#else
  return false;
#endif
}

// Rebuilds a struct/list column in-place after possibly transforming (e.g.,
// decimal-casting) its children.
template <typename TransformChildrenFn>
std::unique_ptr<cudf::column> rebuildWithTransformedChildren(
    std::unique_ptr<cudf::column> col,
    TransformChildrenFn&& transformFn) {
  auto const type = col->type();
  auto const size = col->size();
  auto const nullCount = col->null_count();
  auto contents = col->release();
  transformFn(contents.children);
  return std::make_unique<cudf::column>(
      type,
      size,
      std::move(*contents.data),
      std::move(*contents.null_mask),
      nullCount,
      std::move(contents.children));
}

// Recursively casts columns to the expected Velox type iff the column is:
//  - Decimal type but not the expected Velox type.
//  - Struct type: with any of its children being decimal type but not the
//  expected Velox type. Rebuilt in place with the casted children.
//  - List type: with its `child` being decimal type but not the expected Velox
//  type. Rebuilt in place with the casted children.
std::unique_ptr<cudf::column> castDecimalColumns(
    std::unique_ptr<cudf::column> col,
    const TypePtr& veloxType,
    cuda::stream_ref stream,
    cudf::memory_resources mr) {
  // Decimal type (base case)
  if (veloxType->isDecimal()) {
    auto const targetType = veloxToCudfDataType(veloxType);
    if (col->type() != targetType) {
      return cudf::cast(col->view(), targetType, stream, mr);
    }
    return col;
  }

  // Struct type
  if (veloxType->kind() == TypeKind::ROW) {
    auto const& rowType = veloxType->asRow();
    auto const numChildren = static_cast<size_t>(col->num_children());
    VELOX_CHECK_EQ(
        numChildren,
        rowType.size(),
        "Scanned STRUCT column has {} fields but the expected schema has {}.",
        numChildren,
        rowType.size());
    return rebuildWithTransformedChildren(std::move(col), [&](auto& children) {
      for (size_t i = 0; i < numChildren; ++i) {
        children[i] = castDecimalColumns(
            std::move(children[i]), rowType.childAt(i), stream, mr);
      }
    });
  }

  // List type
  if (veloxType->kind() == TypeKind::ARRAY) {
    // A LIST column stores [offsets, child]; only the child may hold decimal
    // data.
    VELOX_CHECK_EQ(
        col->num_children(),
        2,
        "LIST column must have exactly 2 children: [offsets, child]");
    return rebuildWithTransformedChildren(std::move(col), [&](auto& children) {
      auto const childIdx = cudf::lists_column_view::child_column_index;
      children[childIdx] = castDecimalColumns(
          std::move(children[childIdx]), veloxType->childAt(0), stream, mr);
    });
  }

  return col;
}

// Recursively casts each timestamp leaf to 'target'. TIMESTAMP_DAYS represents
// DATE and keeps its type.
std::unique_ptr<cudf::column> castTimestampColumns(
    std::unique_ptr<cudf::column> column,
    cudf::data_type target,
    cuda::stream_ref stream,
    cudf::memory_resources mr) {
  if (cudf::is_timestamp(column->type()) &&
      column->type().id() != cudf::type_id::TIMESTAMP_DAYS) {
    if (column->type() != target) {
      return cudf::cast(column->view(), target, stream, mr);
    }
  } else if (column->num_children() > 0) {
    return rebuildWithTransformedChildren(
        std::move(column), [&](auto& children) {
          for (auto& child : children) {
            child = castTimestampColumns(std::move(child), target, stream, mr);
          }
        });
  }
  return column;
}

} // namespace

std::unique_ptr<cudf::table> castDecimalColumnsToVeloxTypes(
    std::unique_ptr<cudf::table>&& table,
    std::span<const TypePtr> columnTypes,
    size_t numPrependedColumns,
    cuda::stream_ref stream,
    cudf::memory_resources mr) {
  VELOX_CHECK_EQ(
      numPrependedColumns + columnTypes.size(),
      table->view().num_columns(),
      "Read column types must match the cuDF table width");
  auto columns = table->release();
  for (size_t i = 0; i < columnTypes.size(); ++i) {
    const auto columnIndex = numPrependedColumns + i;
    columns[columnIndex] = castDecimalColumns(
        std::move(columns[columnIndex]), columnTypes[i], stream, mr);
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

cudf::type_id constantTimestampType(
    const CudfHiveConfig& config,
    const config::ConfigBase* session) {
  return config.timestampTypeSession(session).id();
}

CudfSplitReader::CudfSplitReader(
    std::shared_ptr<CudfHiveConnectorSplit> split,
    std::shared_ptr<const HiveTableHandle> tableHandle,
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
    RowTypePtr tableRowType)
    : NvtxHelper(
          nvtx3::rgb{80, 171, 241},
          std::nullopt,
          fmt::format("[split:{}]", split ? split->filePath : "unknown")),
      split_(std::move(split)),
      tableHandle_(std::move(tableHandle)),
      outputType_(outputType),
      readColumnNames_(readColumnNames),
      readColumnTypes_(outputType->children()),
      fileHandleFactory_(fileHandleFactory),
      executor_(executor),
      connectorQueryCtx_(connectorQueryCtx),
      ioStatistics_(ioStatistics),
      ioStats_(ioStats),
      subfieldFilters_(std::move(subfieldFilters)),
      sessionTimestampType_(cudfHiveConfig->timestampTypeSession(
          connectorQueryCtx->sessionProperties())),
      cudfHiveConfig_(cudfHiveConfig),
      pool_(connectorQueryCtx->memoryPool()),
      tableRowType_(std::move(tableRowType)),
      scanFilterAst_(std::move(scanFilterAst)),
      pushdownFilter_(scanFilterAst_),
      logicalFilter_(scanFilterAst_),
      baseReaderOpts_(pool_, nullptr) {
  VELOX_CHECK_NOT_NULL(subfieldFilters_);
  VELOX_CHECK_GE(
      readColumnNames_.size(),
      readColumnTypes_.size(),
      "Read columns must include all output columns");
  if (readColumnNames_.size() > readColumnTypes_.size()) {
    const auto& dataColumns = tableHandle_->dataColumns();
    VELOX_CHECK_NOT_NULL(
        dataColumns,
        "Table schema is required to resolve filter-only column types");
    for (size_t i = readColumnTypes_.size(); i < readColumnNames_.size(); ++i) {
      readColumnTypes_.push_back(dataColumns->findChild(readColumnNames_[i]));
    }
  }
  VELOX_DCHECK_EQ(readColumnNames_.size(), readColumnTypes_.size());
  baseReaderOpts_.setDataIoStats(ioStatistics_);
  baseReaderOpts_.setMetadataIoStats(ioStatistics_);

  // The cuDF path doesn't use
  // connector::FileSplitReader::configureReaderOptions() to apply
  // configurations so load-quantum, max-coalesced-bytes and
  // max-coalesced-distance-bytes are applied here so a tuned load-quantum
  // reaches CachedBufferedInput.
  const ::facebook::velox::connector::hive::HiveConfig hiveConfig(
      cudfHiveConfig_->config());
  const auto* sessionProperties = connectorQueryCtx_->sessionProperties();
  baseReaderOpts_.setLoadQuantum(hiveConfig.loadQuantum(sessionProperties));
  baseReaderOpts_.setMaxCoalesceBytes(
      hiveConfig.maxCoalescedBytes(sessionProperties));
  baseReaderOpts_.setMaxCoalesceDistance(
      hiveConfig.maxCoalescedDistanceBytes(sessionProperties));
}

CudfSplitReader::~CudfSplitReader() = default;

void CudfSplitReader::prepareSplitInternal(
    dwio::common::RuntimeStats& /*runtimeStats*/) {
  // No columns to read (e.g. `count(*)`): take the row count from the footer.
  if (readColumnNames_.empty()) {
    VELOX_CHECK_NULL(
        pushdownFilter(),
        "A footer-derived row count cannot honor a pushed-down filter");
    return;
  }

  createRowReader();
}

void CudfSplitReader::prepareSplit(dwio::common::RuntimeStats& runtimeStats) {
  stream_ = cudfGlobalStreamPool().get_stream();
  createReader();
  if (emptySplit_) {
    return;
  }
  prepareSplitInternal(runtimeStats);

  // Update runtime stats.
  if (isSplitSkipped()) {
    runtimeStats.skippedSplits++;
    // An unbounded length means the whole file, whose size the split does not
    // carry, so it contributes no byte count.
    if (split_->length != std::numeric_limits<uint64_t>::max()) {
      runtimeStats.skippedSplitBytes += static_cast<int64_t>(split_->length);
    }
  } else {
    runtimeStats.processedSplits++;
  }
}

std::optional<TableChunk> CudfSplitReader::next(uint64_t /*size*/) {
  VELOX_NVTX_OPERATOR_FUNC_RANGE();

  // Record start time before reading chunk
  auto startTimeUs = SteadyTime::now<std::chrono::microseconds>();

  auto chunkOpt = readNextChunk();
  if (!chunkOpt.has_value()) {
    return std::nullopt;
  }

  // Filters applied in readNextChunk() compare at the read units; callers see
  // only the session unit.
  if (timestampReadType_) {
    auto columns = chunkOpt->table->release();
    for (auto& column : columns) {
      column = castTimestampColumns(
          std::move(column),
          sessionTimestampType_,
          stream_,
          withTempMr(get_output_mr()));
    }
    chunkOpt->table = std::make_unique<cudf::table>(std::move(columns));
  }

  TotalScanTimeCallbackData* callbackData =
      new TotalScanTimeCallbackData{startTimeUs, ioStatistics_};

  // Launch host callback to calculate timing when scan completes
  cudaLaunchHostFunc(
      stream_.get(), &CudfSplitReader::totalScanTimeCalculator, callbackData);

  return chunkOpt;
}

void CudfSplitReader::setConnectorQueryCtx(
    const ConnectorQueryCtx* connectorQueryCtx) {
  VELOX_CHECK_NOT_NULL(connectorQueryCtx);
  // A preloaded split can be adopted by a driver with a different memory pool.
  // Only the context pointer changes; 'pool_' and its buffers stay with the
  // pool that allocated them.
  connectorQueryCtx_ = connectorQueryCtx;
}

std::optional<TableChunk> CudfSplitReader::readNextChunk() {
  if (readColumnNames_.empty()) {
    // A Velox vector holds at most `vector_size_t` rows, so the footer row
    // count of a larger split is returned over several tables.
    const auto numRows = std::min<std::size_t>(
        splitRowCount_,
        static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()));
    if (numRows == 0) {
      return std::nullopt;
    }
    splitRowCount_ -= numRows;
    return TableChunk{
        std::make_unique<cudf::table>(
            std::vector<std::unique_ptr<cudf::column>>{}),
        static_cast<vector_size_t>(numRows)};
  }

  VELOX_CHECK_NOT_NULL(baseRowReader_, "cuDF row reader not present");

  auto chunk = baseRowReader_->next();
  if (not chunk.has_value()) {
    return std::nullopt;
  }
  chunk->table = castDecimalColumnsToVeloxTypes(
      std::move(chunk->table),
      readColumnTypes_,
      prependRowIndex_ ? 1 : 0,
      stream_,
      determineCudfMemoryResource());
  return chunk;
}

void CudfSplitReader::startColumnChunkFetch() {
  if (baseRowReader_ != nullptr) {
    baseRowReader_->startFetch();
  }
}

void CudfSplitReader::resetSplit() {
  baseRowReader_.reset();
  baseReader_.reset();
  dataSource_.reset();
  emptySplit_ = false;
  baseReadOffset_ = 0;
  splitRowCount_ = 0;
}

const std::unordered_set<std::string>& CudfSplitReader::fileColumnNames()
    const {
  VELOX_CHECK_NOT_NULL(
      baseReader_, "fileColumnNames() must be called after prepareSplit()");
  return baseReader_->fileColumnNames();
}

bool CudfSplitReader::isSplitSkipped() const {
  return false;
}

namespace {

// Names the split's file for cuDF, with its size when the split carries one,
// so that a remote open skips the request for the size.
cudf::io::source_info makeSourceInfo(const CudfHiveConnectorSplit& split) {
  cudf::io::filepath_source source{.path = split.filePath};
  if (const auto fileSize = split.fileSize()) {
    source.size = static_cast<std::size_t>(*fileSize);
  }
  return cudf::io::source_info{
      std::vector<cudf::io::filepath_source>{std::move(source)}};
}

} // namespace

bool CudfSplitReader::ignoreMissingFiles() const {
  const HiveConfig hiveConfig(cudfHiveConfig_->config());
  return hiveConfig.ignoreMissingFiles(connectorQueryCtx_->sessionProperties());
}

void CudfSplitReader::markSplitEmpty() {
  emptySplit_ = true;
  baseReader_.reset();
  dataSource_.reset();
}

void CudfSplitReader::setupCudfDataSource() {
  if (dataSource_ or emptySplit_) {
    return;
  }

  const auto useBufferedInput = cudfHiveConfig_->useBufferedInputSession(
      connectorQueryCtx_->sessionProperties());

  VELOX_CHECK(
      not isAbfsPath(split_->filePath) or useBufferedInput,
      "ABFS blobs require buffered input data source. "
      "Set the session property '{}' (or connector property '{}') to 'true'. "
      "Blob Path: {}.",
      CudfHiveConfig::kUseBufferedInputSession,
      CudfHiveConfig::kUseBufferedInput,
      split_->filePath);

  const bool ignoreMissingFiles = this->ignoreMissingFiles();

  // Helper to create a KvikIO data source.
  auto makeKvikioDataSource = [&]() {
    try {
      dataSource_ = std::move(
          cudf::io::make_datasources(makeSourceInfo(*split_)).front());
    } catch (const std::system_error& e) {
      // KvikIO preserves errno for local opens only.
      // TODO: Ignore missing remote files once KvikIO reports them
      // distinctly.
      if (ignoreMissingFiles and
          e.code() == std::errc::no_such_file_or_directory) {
        markSplitEmpty();
        return;
      }
      throw;
    }
  };

  // Use KvikIO data source if we don't want to use the BufferedInput source
  if (not useBufferedInput) {
    VLOG(1) << fmt::format(
        "Using KvikIO data source for file: {}", split_->filePath);
    makeKvikioDataSource();
    return;
  }

  auto fileHandleCachePtr = FileHandleCachedPtr{};
  try {
    const auto fileHandleKey = FileHandleKey{
        .filename = split_->filePath,
        .tokenProvider = connectorQueryCtx_->fsTokenProvider()};
    auto fileProperties = split_->properties.value_or(FileProperties{});
    // The size can also come from the $file_size info column.
    fileProperties.fileSize = split_->fileSize();
    fileProperties.cancellationToken = connectorQueryCtx_->cancellationToken();
    fileHandleCachePtr = fileHandleFactory_->generate(
        fileHandleKey, &fileProperties, ioStats_ ? ioStats_.get() : nullptr);
    VELOX_CHECK_NOT_NULL(fileHandleCachePtr.get());
  } catch (const VeloxRuntimeError& e) {
    if (ignoreMissingFiles) {
      if (e.errorCode() == error_code::kFileNotFound) {
        markSplitEmpty();
        return;
      }
      // Rethrow actual filesystem errors only. Unsupported paths may fall back
      // to KvikIO.
      if (filesystems::isPathSupportedByRegisteredFileSystems(
              split_->filePath)) {
        throw;
      }
    }
    // ABFS blobs can not fall back to KvikIO. Throw the original error.
    if (isAbfsPath(split_->filePath)) {
      VELOX_USER_FAIL(
          "Failed to generate file handle cache for ABFS blob. Ensure "
          "registerAbfsFileSystem() and registerAzureClientProvider() have "
          "been called and the connector config provides Azure credentials. "
          "Blob path: {}. Error: {}.",
          split_->filePath,
          e.what());
    }

    LOG(WARNING) << fmt::format(
        "Failed to generate file handle cache for file. Falling back to KvikIO. Path: {}",
        split_->filePath);
    makeKvikioDataSource();
    return;
  }

  // Here we keep adding new entries to CacheTTLController when new
  // fileHandles are generated, if CacheTTLController was created. Creator of
  // CacheTTLController needs to make sure a size control strategy was
  // available such as removing aged out entries.
  if (auto* cacheTTLController = cache::CacheTTLController::getInstance()) {
    cacheTTLController->addOpenFileInfo(fileHandleCachePtr->uuid.id());
  }

  auto bufferedInput =
      velox::connector::BufferedInputBuilder::getInstance()->create(
          *fileHandleCachePtr,
          baseReaderOpts_,
          connectorQueryCtx_,
          ioStatistics_,
          ioStats_,
          executor_);
  if (not bufferedInput) {
    // ABFS blobs can not fall back to KvikIO
    if (isAbfsPath(split_->filePath)) {
      VELOX_USER_FAIL(
          "Failed to create buffered input data source for the ABFS blob. Ensure that the registered "
          "BufferedInputBuilder is ABFS-aware. Blob path: {}.",
          split_->filePath);
    }

    LOG(WARNING) << fmt::format(
        "Failed to create buffered input data source for file. Falling back to the KvikIO. Path: {}",
        split_->filePath);
    makeKvikioDataSource();
    return;
  }
  dataSource_ =
      std::make_unique<BufferedInputDataSource>(std::move(bufferedInput));
}

cudf::memory_resources CudfSplitReader::determineCudfMemoryResource() const {
  return withTempMr(get_output_mr());
}

void CudfSplitReader::createReader() {
  // Setup the datasource
  setupCudfDataSource();
  if (emptySplit_) {
    return;
  }

  try {
    baseReader_ = createCudfReader(
        *split_,
        dataSource_,
        *cudfHiveConfig_,
        connectorQueryCtx_->sessionProperties());
  } catch (const VeloxRuntimeError& e) {
    // An open that knows the file size sends no request to the storage, so a
    // missing file first shows at the metadata read.
    if (ignoreMissingFiles() and e.errorCode() == error_code::kFileNotFound) {
      markSplitEmpty();
      return;
    }
    throw;
  }
  baseReadOffset_ = baseReader_->splitStartRow();
  splitRowCount_ = baseReader_->splitRowCount();
  setupSplitFilters();
}

void CudfSplitReader::setupSplitFilters() {
  const auto& subfieldFilters = *subfieldFilters_;
  const auto hasDecimalFilter =
      hasDecimalSubfieldFilter(subfieldFilters, tableRowType_);
  const auto hasTimestampFilter =
      hasTimestampSubfieldFilter(subfieldFilters, tableRowType_);
  if (not hasDecimalFilter and not hasTimestampFilter) {
    return;
  }

  const auto timestampType = sessionTimestampType_.id();
  SubfieldFilterTimestampTypes timestampTypes;
  if (hasTimestampFilter) {
    auto readTypes = baseReader_->timestampReadTypes(timestampType);
    timestampTypes = std::move(readTypes.columnTypes);
    logicalFilter_ = createAstFromSubfieldFilters(
        subfieldFilters,
        tableRowType_,
        {.timestampTypes = &timestampTypes, .timestampType = timestampType});
    timestampReadType_ = readTypes.readType;
  }
  // Without a decimal filter, the pushdown AST would match the one above.
  if (not hasDecimalFilter) {
    pushdownFilter_ = logicalFilter_;
    return;
  }
  const auto decimalTypes = baseReader_->decimalTypes(tableRowType_);
  pushdownFilter_ = createAstFromSubfieldFilters(
      subfieldFilters,
      tableRowType_,
      {.decimalTypes = &decimalTypes,
       .timestampTypes = &timestampTypes,
       .timestampType = timestampType});
}

void CudfSplitReader::createRowReader() {
  baseRowReader_ = baseReader_->createRowReader(
      {.columnNames = readColumnNames_,
       .filter = pushdownFilter(),
       .prependRowIndex = prependRowIndex_,
       .timestampType = timestampReadType_.value_or(sessionTimestampType_),
       .stream = stream_,
       .mr = determineCudfMemoryResource()});
}

void CudfSplitReader::totalScanTimeCalculator(void* userData) {
  TotalScanTimeCallbackData* data =
      static_cast<TotalScanTimeCallbackData*>(userData);

  // Record end time in callback
  auto endTimeUs = SteadyTime::now<std::chrono::microseconds>();

  // Calculate elapsed time in microseconds and convert to nanoseconds
  auto elapsedUs = endTimeUs - data->startTimeUs;
  auto elapsedNs = elapsedUs * 1000; // Convert microseconds to nanoseconds

  // Update totalScanTime
  data->ioStatistics->incTotalScanTimeNs(elapsedNs);

  delete data;
}

} // namespace facebook::velox::cudf_velox::connector::hive
