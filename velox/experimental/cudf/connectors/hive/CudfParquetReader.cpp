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
#include "velox/experimental/cudf/connectors/hive/CudfParquetReader.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReaderByteFetch.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"

#include "velox/connectors/hive/HiveConfig.h"
#include "velox/functions/lib/string/StringImpl.h"

#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/utilities/traits.hpp>

#include <nvtx3/nvtx3.hpp>

#include <algorithm>
#include <limits>
#include <ranges>
#include <span>

namespace facebook::velox::cudf_velox::connector::hive {

namespace {

std::optional<cudf::type_id> parquetIntegerType(
    const cudf::io::parquet::SchemaElement& schema) {
  using LogicalType = cudf::io::parquet::LogicalType;
  using ParquetType = cudf::io::parquet::Type;

  if (schema.logical_type.has_value()) {
    if (schema.logical_type->type != LogicalType::INTEGER) {
      return std::nullopt;
    }
    const auto isSigned = schema.logical_type->is_signed();
    switch (schema.logical_type->bit_width()) {
      case 8:
        return isSigned ? cudf::type_id::INT8 : cudf::type_id::UINT8;
      case 16:
        return isSigned ? cudf::type_id::INT16 : cudf::type_id::UINT16;
      case 32:
        return isSigned ? cudf::type_id::INT32 : cudf::type_id::UINT32;
      case 64:
        return isSigned ? cudf::type_id::INT64 : cudf::type_id::UINT64;
      default:
        VELOX_FAIL(
            "Invalid Parquet integer bit width: {}",
            schema.logical_type->bit_width());
    }
  }
  switch (schema.type) {
    case ParquetType::INT32:
      return cudf::type_id::INT32;
    case ParquetType::INT64:
      return cudf::type_id::INT64;
    default:
      return std::nullopt;
  }
}

std::optional<SubfieldFilterDecimalType> parquetDecimalType(
    const cudf::io::parquet::SchemaElement& schema) {
  using ParquetType = cudf::io::parquet::Type;

  if (!schema.logical_type.has_value() ||
      schema.logical_type->type != cudf::io::parquet::LogicalType::DECIMAL) {
    if (const auto integerType = parquetIntegerType(schema)) {
      return SubfieldFilterDecimalType{*integerType, 0};
    }
    return std::nullopt;
  }

  const auto scale = schema.decimal_scale;
  VELOX_CHECK_EQ(
      schema.logical_type->scale(),
      scale,
      "Parquet decimal logical type and schema element scales differ");
  auto decimalType = [&]() -> cudf::type_id {
    switch (schema.type) {
      case ParquetType::INT32:
        return cudf::type_id::DECIMAL32;
      case ParquetType::INT64:
        return cudf::type_id::DECIMAL64;
      case ParquetType::FIXED_LEN_BYTE_ARRAY:
        VELOX_CHECK_GT(
            schema.type_length,
            0,
            "Invalid fixed-length Parquet decimal width");
        if (std::cmp_less_equal(schema.type_length, sizeof(int32_t))) {
          return cudf::type_id::DECIMAL32;
        }
        if (std::cmp_less_equal(schema.type_length, sizeof(int64_t))) {
          return cudf::type_id::DECIMAL64;
        }
        if (std::cmp_less_equal(schema.type_length, sizeof(int128_t))) {
          return cudf::type_id::DECIMAL128;
        }
        VELOX_FAIL(
            "Unsupported fixed-length Parquet decimal width: {}",
            schema.type_length);
      case ParquetType::BYTE_ARRAY: {
        const auto precision = schema.logical_type->precision();
        VELOX_CHECK_GT(
            precision, 0, "Parquet decimal is missing a valid precision");
        VELOX_CHECK_LE(
            precision,
            LongDecimalType::kMaxPrecision,
            "Parquet decimal precision exceeds the maximum supported precision");
        if (precision <= std::numeric_limits<int32_t>::digits10) {
          return cudf::type_id::DECIMAL32;
        }
        if (precision <= std::numeric_limits<int64_t>::digits10) {
          return cudf::type_id::DECIMAL64;
        }
        return cudf::type_id::DECIMAL128;
      }
      default:
        VELOX_FAIL(
            "Unsupported physical Parquet type for decimal column: {}",
            static_cast<int32_t>(schema.type));
    }
  }();
  return SubfieldFilterDecimalType{decimalType, scale};
}

// 'columnNames' holds the names of the top-level columns of 'metadataSchema',
// in file order.
SubfieldFilterDecimalTypes parquetDecimalTypes(
    std::span<const cudf::io::parquet::SchemaElement> metadataSchema,
    std::span<const std::string> columnNames,
    const RowTypePtr& readerSchema) {
  const auto& children = metadataSchema.front().children_idx;
  SubfieldFilterDecimalTypes decimalTypes;
  for (size_t i = 0; i < children.size(); ++i) {
    const auto& child = metadataSchema[children[i]];
    const auto& name = columnNames[i];
    const auto index = readerSchema->getChildIdxIfExists(name);
    if (!index.has_value()) {
      continue;
    }
    const auto& logicalType = readerSchema->childAt(*index);
    if (logicalType->isDecimal()) {
      if (auto decimalType = parquetDecimalType(child)) {
        if (cudf::is_fixed_point(cudf::data_type{decimalType->type})) {
          const auto [_, tableScale] = getDecimalPrecisionScale(*logicalType);
          VELOX_CHECK_LE(
              decimalType->scale,
              tableScale,
              "Parquet decimal scale of '{}' exceeds the table scale",
              name);
        }
        decimalTypes.emplace(name, *decimalType);
      }
    }
  }
  return decimalTypes;
}

// 'columnNames' holds the names of the top-level columns of 'schema', in file
// order.
SubfieldFilterTimestampTypes parquetTimestampTypes(
    std::span<const cudf::io::parquet::SchemaElement> schema,
    std::span<const std::string> columnNames) {
  using ParquetType = cudf::io::parquet::Type;
  using ConvertedType = cudf::io::parquet::ConvertedType;
  const auto& children = schema.front().children_idx;
  SubfieldFilterTimestampTypes types;
  for (size_t i = 0; i < children.size(); ++i) {
    const auto& column = schema[children[i]];
    std::optional<cudf::type_id> type;
    if (column.type == ParquetType::INT96) {
      type = cudf::type_id::TIMESTAMP_NANOSECONDS;
    } else if (column.logical_type.has_value()) {
      const auto& logical = *column.logical_type;
      if (logical.is_timestamp_millis()) {
        type = cudf::type_id::TIMESTAMP_MILLISECONDS;
      } else if (logical.is_timestamp_micros()) {
        type = cudf::type_id::TIMESTAMP_MICROSECONDS;
      } else if (logical.is_timestamp_nanos()) {
        type = cudf::type_id::TIMESTAMP_NANOSECONDS;
      }
    } else if (column.converted_type == ConvertedType::TIMESTAMP_MILLIS) {
      type = cudf::type_id::TIMESTAMP_MILLISECONDS;
    } else if (column.converted_type == ConvertedType::TIMESTAMP_MICROS) {
      type = cudf::type_id::TIMESTAMP_MICROSECONDS;
    }
    if (type) {
      types.emplace(columnNames[i], *type);
    }
  }
  return types;
}

// cuDF overrides the timestamp unit for all of a file's columns at once and
// decodes INT96 as int64 nanoseconds, which overflow outside 1677-2262. Read
// files with any INT96 column as microseconds unless the session asks for
// nanoseconds; otherwise keep each column's native unit (EMPTY).
cudf::data_type parquetTimestampReadType(
    std::span<const cudf::io::parquet::SchemaElement> schema,
    cudf::type_id sessionType) {
  if (std::ranges::none_of(schema, [](const auto& element) {
        return element.type == cudf::io::parquet::Type::INT96;
      })) {
    return cudf::data_type{cudf::type_id::EMPTY};
  }
  return cudf::data_type{
      sessionType == cudf::type_id::TIMESTAMP_NANOSECONDS
          ? sessionType
          : cudf::type_id::TIMESTAMP_MICROSECONDS};
}

// Reads a split's Parquet file with cuDF's hybrid scan reader, one pass of
// row groups at a time.
class CudfParquetRowReader final : public CudfRowReader {
 public:
  using HybridScanReader =
      cudf::io::parquet::experimental::hybrid_scan_multifile;

  // Sets up the page indexes of 'reader' and selects the row group passes
  // to read. 'readerOptions' must be those 'reader' was created with.
  CudfParquetRowReader(
      std::unique_ptr<HybridScanReader> reader,
      cudf::io::parquet_reader_options readerOptions,
      std::shared_ptr<cudf::io::datasource> dataSource,
      std::size_t chunkReadLimit,
      std::size_t passReadLimit,
      bool serializeIoRequests,
      cuda::stream_ref stream,
      cudf::memory_resources mr,
      std::string filePath);

  ~CudfParquetRowReader() override;

  void startFetch() override;

  std::optional<TableChunk> next() override;

 private:
  // Stores row group indices for one Parquet source.
  using RowGroupIndices = std::vector<cudf::size_type>;

  // Stores row group indices by split.
  using RowGroupIndicesBySplit = std::vector<RowGroupIndices>;

  // Stores per-split row group indices by read pass.
  using RowGroupPasses = std::vector<RowGroupIndicesBySplit>;

  // Tracks how far the row group passes of the current split have been read.
  struct RowGroupPassState {
    // Row groups to read, indexed as passes[pass][split][rowGroup], in read
    // order.
    RowGroupPasses passes;

    // The pass being materialized.
    size_t currentPass{0};

    // Whether the chunked read of the current pass has been set up.
    bool isChunkingSetup{false};

    // Owns the device data of the current pass.
    ByteRangeFetch fetch;
  };

  // Setup Parquet column and offset indexes for the cudf split reader.
  void setupPageIndexes();

  // Return the row groups to read, grouped into passes bounded by the pass
  // read limit. Empty when the split has no row groups left after pruning.
  RowGroupPasses selectRowGroupPasses();

  // Wait for the column chunks of the current pass, fetching them first if
  // that has not started yet, and set up its chunked read.
  void setupChunkingForCurrentPass();

  // Wait for any reads of the current pass, then release its column chunk data.
  void releaseCurrentPassData();

  const std::shared_ptr<cudf::io::datasource> dataSource_;
  const cudf::io::parquet_reader_options readerOptions_;
  const std::unique_ptr<HybridScanReader> splitReader_;

  // Chunk and pass read limits resolved from the session.
  const std::size_t chunkReadLimit_;
  const std::size_t passReadLimit_;
  const bool serializeIoRequests_;

  const cuda::stream_ref stream_;

  // Allocates the tables next() returns. cuDF keeps the resources a pass is
  // set up with for every table of the pass.
  const cudf::memory_resources mr_;

  // Names the file in a log of a failure to discard its reads.
  const std::string filePath_;

  RowGroupPassState passState_;
};

CudfParquetRowReader::CudfParquetRowReader(
    std::unique_ptr<HybridScanReader> reader,
    cudf::io::parquet_reader_options readerOptions,
    std::shared_ptr<cudf::io::datasource> dataSource,
    std::size_t chunkReadLimit,
    std::size_t passReadLimit,
    bool serializeIoRequests,
    cuda::stream_ref stream,
    cudf::memory_resources mr,
    std::string filePath)
    : dataSource_(std::move(dataSource)),
      readerOptions_(std::move(readerOptions)),
      splitReader_(std::move(reader)),
      chunkReadLimit_(chunkReadLimit),
      passReadLimit_(passReadLimit),
      serializeIoRequests_(serializeIoRequests),
      stream_(stream),
      mr_(mr),
      filePath_(std::move(filePath)) {
  setupPageIndexes();
  passState_.passes = selectRowGroupPasses();
}

CudfParquetRowReader::~CudfParquetRowReader() {
  // A split abandoned before it is read, e.g. when the task is cancelled while
  // the preloader prepares it, can still have reads in flight or queued.
  try {
    releaseCurrentPassData();
  } catch (const std::exception& e) {
    // The data of a failed read is being dropped anyway, so the failure must
    // not propagate out of the destructor.
    LOG(ERROR) << fmt::format(
        "Failed to discard the reads of an abandoned split. Path: {}. Error: {}.",
        filePath_,
        e.what());
  }
}

std::optional<TableChunk> CudfParquetRowReader::next() {
  if (passState_.currentPass >= passState_.passes.size()) {
    return std::nullopt;
  }

  if (not passState_.isChunkingSetup) {
    setupChunkingForCurrentPass();
    VELOX_CHECK(
        splitReader_->has_next_table_chunk(),
        "cuDF row group pass did not produce a table chunk");
  }

  auto tableWithMetadata = splitReader_->materialize_all_columns_chunk();

  // This was the last chunk of the pass. Drop its fetch buffers and begin
  // I/O for the next pass while the caller consumes this table.
  if (not splitReader_->has_next_table_chunk()) {
    releaseCurrentPassData();
    passState_.isChunkingSetup = false;
    ++passState_.currentPass;
    if (passState_.currentPass < passState_.passes.size()) {
      startFetch();
    } else {
      passState_.passes.clear();
    }
  }

  const auto numRows = tableWithMetadata.tbl->num_rows();
  return TableChunk{std::move(tableWithMetadata.tbl), numRows};
}

void CudfParquetRowReader::startFetch() {
  // Return if there's no passes or if the fetch is already started or if
  // the chunking is already setup.
  if (passState_.currentPass >= passState_.passes.size() or
      passState_.fetch.pending.valid() or passState_.isChunkingSetup) {
    return;
  }

  const auto& rowGroupIndices = passState_.passes[passState_.currentPass];

  // Byte ranges are flattened across sources; the source index map is only
  // needed once a reader spans multiple data sources.
  const auto columnChunkByteRanges =
      splitReader_
          ->all_column_chunks_byte_ranges(rowGroupIndices, readerOptions_)
          .first;

  const nvtx3::scoped_range range{"startColumnChunkFetch"};
  passState_.fetch = fetchByteRangesAsync(
      dataSource_,
      columnChunkByteRanges,
      serializeIoRequests_,
      stream_,
      tempMrs());
}

void CudfParquetRowReader::setupChunkingForCurrentPass() {
  // No-op when the fetch was already started while preparing the split.
  startFetch();

  // Wait for all reads of the pass to complete.
  passState_.fetch.wait();

  splitReader_->setup_chunking_for_all_columns(
      chunkReadLimit_,
      passReadLimit_,
      passState_.passes[passState_.currentPass],
      passState_.fetch.data,
      readerOptions_,
      stream_,
      mr_);

  passState_.isChunkingSetup = true;
}

void CudfParquetRowReader::releaseCurrentPassData() {
  // Queued or active reads can still write into the buffers being released.
  passState_.fetch.wait();
  passState_.fetch = {};
}

void CudfParquetRowReader::setupPageIndexes() {
  const auto pageIndexByteRanges = splitReader_->page_index_byte_ranges();

  // No page index bytes
  if (std::ranges::all_of(pageIndexByteRanges, [](const auto& byteRange) {
        return byteRange.is_empty();
      })) {
    return;
  }

  [[maybe_unused]] auto [pageIndexBuffers, pageIndexData] =
      fetchPageIndexes(dataSource_, pageIndexByteRanges);
  splitReader_->setup_page_indexes(pageIndexData);
}

CudfParquetRowReader::RowGroupPasses
CudfParquetRowReader::selectRowGroupPasses() {
  auto rowGroupIndices = splitReader_->all_row_groups(readerOptions_);

  // Filter row groups using row group byte ranges
  if (readerOptions_.get_skip_bytes() > 0 or
      readerOptions_.get_num_bytes().has_value()) {
    rowGroupIndices = splitReader_->filter_row_groups_with_byte_range(
        rowGroupIndices, readerOptions_);
  }

  // Filter row groups using column chunk statistics
  if (readerOptions_.get_filter().has_value()) {
    rowGroupIndices = splitReader_->filter_row_groups_with_stats(
        rowGroupIndices, readerOptions_, stream_, tempMrs());
  }

  // No row groups to read.
  if (std::ranges::all_of(rowGroupIndices, [](const auto& sourceRowGroups) {
        return sourceRowGroups.empty();
      })) {
    return {};
  }

  // Construct row group passes using all (or selected) columns for pass memory
  // estimation.
  return splitReader_->construct_row_group_passes(
      cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS,
      rowGroupIndices,
      passReadLimit_,
      readerOptions_);
}

// File rows of the row groups that start in a split.
struct SplitRowRange {
  std::size_t startRow{0};
  std::size_t numRows{0};
};

// Returns the rows of the row groups that start in 'split'. Implements the
// same logic as filter_row_groups_with_byte_range() of cuDF's hybrid scan
// reader.
SplitRowRange computeSplitRowRange(
    const cudf::io::parquet::FileMetaData& metadata,
    const CudfHiveConnectorSplit& split) {
  const auto rowGroupOffset = [](const auto& rowGroup) {
    if (rowGroup.file_offset.has_value()) {
      return rowGroup.file_offset.value();
    }
    if (rowGroup.columns.front().file_offset != 0) {
      return rowGroup.columns.front().file_offset;
    }
    const auto& column = rowGroup.columns.front().meta_data;
    return column.dictionary_page_offset != 0
        ? std::min(column.dictionary_page_offset, column.data_page_offset)
        : column.data_page_offset;
  };

  std::size_t startRow{0};
  std::size_t numRows{0};
  for (const auto& rowGroup : metadata.row_groups) {
    VELOX_CHECK(
        not rowGroup.columns.empty(),
        "Parquet footer reports a row group with no column chunks");
    const auto offset = rowGroupOffset(rowGroup);
    if (std::cmp_less(offset, split.start)) {
      startRow += rowGroup.num_rows;
    } else if (std::cmp_less(offset - split.start, split.size())) {
      numRows += rowGroup.num_rows;
    }
  }
  return {.startRow = startRow, .numRows = numRows};
}

} // namespace

CudfParquetReader::CudfParquetReader(
    const CudfHiveConnectorSplit& split,
    std::shared_ptr<cudf::io::datasource> dataSource,
    const CudfHiveConfig& cudfHiveConfig,
    const config::ConfigBase* sessionProperties)
    : dataSource_(std::move(dataSource)), filePath_(split.filePath) {
  VELOX_CHECK_NOT_NULL(dataSource_);
  const ::facebook::velox::connector::hive::HiveConfig hiveConfig(
      cudfHiveConfig.config());
  caseInsensitiveColumnNames_ =
      hiveConfig.isFileColumnNamesReadAsLowerCase(sessionProperties);

  // Wrap the existing datasource without transferring ownership.
  std::vector<std::unique_ptr<cudf::io::datasource>> sources;
  sources.push_back(cudf::io::datasource::create(dataSource_.get()));
  fileMetaDatas_ = cudf::io::read_parquet_footers(sources);
  // A reader spanning multiple sources also needs the byte range source index
  // map to fetch column chunks from the matching data source.
  VELOX_CHECK_EQ(
      fileMetaDatas_.size(),
      1,
      "A split must read exactly one Parquet footer: {}",
      filePath_);

  cacheSchemaFromMetadata(split);
  setupReaderOptions(split, cudfHiveConfig, sessionProperties);
}

void CudfParquetReader::cacheSchemaFromMetadata(
    const CudfHiveConnectorSplit& split) {
  const auto& metadata = fileMetaDatas_.front();
  VELOX_CHECK(not metadata.schema.empty(), "Parquet footer schema is empty");
  VELOX_CHECK_GE(
      metadata.num_rows, 0, "Parquet footer reports negative row count");
  const auto rowRange = computeSplitRowRange(metadata, split);
  splitStartRow_ = rowRange.startRow;
  splitRowCount_ = rowRange.numRows;

  const auto& root = metadata.schema.front();
  columnNames_.reserve(root.children_idx.size());
  for (const auto childIndex : root.children_idx) {
    VELOX_CHECK_LT(
        childIndex,
        metadata.schema.size(),
        "Parquet schema child index out of range");
    const auto& name = metadata.schema[childIndex].name;
    columnNames_.push_back(
        caseInsensitiveColumnNames_
            ? functions::stringImpl::utf8StrToLowerCopy(name)
            : name);
  }
  fileColumnNames_.insert(columnNames_.begin(), columnNames_.end());
}

const std::vector<cudf::io::parquet::SchemaElement>& CudfParquetReader::schema()
    const {
  VELOX_CHECK(
      not fileMetaDatas_.empty(),
      "The file schema must be read before createRowReader()");
  return fileMetaDatas_.front().schema;
}

SubfieldFilterDecimalTypes CudfParquetReader::decimalTypes(
    const RowTypePtr& filterType) const {
  return parquetDecimalTypes(schema(), columnNames_, filterType);
}

TimestampReadTypes CudfParquetReader::timestampReadTypes(
    cudf::type_id sessionType) const {
  TimestampReadTypes types{
      .readType = parquetTimestampReadType(schema(), sessionType),
      .columnTypes = parquetTimestampTypes(schema(), columnNames_)};
  // A read type replaces the unit of every column.
  if (types.readType.id() != cudf::type_id::EMPTY) {
    std::ranges::fill(
        types.columnTypes | std::views::values, types.readType.id());
  }
  return types;
}

void CudfParquetReader::setupReaderOptions(
    const CudfHiveConnectorSplit& split,
    const CudfHiveConfig& cudfHiveConfig,
    const config::ConfigBase* sessionProperties) {
  // Reader options
  readerOptions_ =
      cudf::io::parquet_reader_options::builder()
          .use_pandas_metadata(
              cudfHiveConfig.isUsePandasMetadataSession(sessionProperties))
          .use_arrow_schema(
              cudfHiveConfig.isUseArrowSchemaSession(sessionProperties))
          .allow_mismatched_pq_schemas(
              cudfHiveConfig.isAllowMismatchedCudfHiveSchemasSession(
                  sessionProperties))
          // cuDF currently only folds ASCII letters, unlike the CPU reader's
          // UTF-8 folding, so non-ASCII names (rare case) that differ in case
          // do not match.
          .case_sensitive_names(not caseInsensitiveColumnNames_)
          .build();

  // Set skip_bytes and num_bytes if available
  if (split.start != 0) {
    readerOptions_.set_skip_bytes(split.start);
  }
  if (split.size() != std::numeric_limits<uint64_t>::max()) {
    readerOptions_.set_num_bytes(split.size());
  }

  chunkReadLimit_ = cudfHiveConfig.maxChunkReadLimitSession(sessionProperties);
  passReadLimit_ = cudfHiveConfig.maxPassReadLimitSession(sessionProperties);
  serializeIoRequests_ =
      cudfHiveConfig.serializeIoRequestsSession(sessionProperties);
}

std::unique_ptr<CudfRowReader> CudfParquetReader::createRowReader(
    const CudfRowReaderOptions& options) {
  VELOX_CHECK(
      not fileMetaDatas_.empty(),
      "createRowReader() was called more than once");
  VELOX_CHECK(
      not options.columnNames.empty(),
      "A cuDF parquet row reader must read at least one column");

  // Check if we are reading all columns in order
  const auto readAllFileColumns = columnNames_ == options.columnNames;

  auto readerOptions = readerOptions_;
  readerOptions.set_timestamp_type(options.timestampType);
  if (options.filter != nullptr) {
    readerOptions.set_filter(*options.filter);
  }

  // Skip column selection when reading every file column in file order
  if (not readAllFileColumns) {
    readerOptions.set_column_names(options.columnNames);
  }

  if (options.prependRowIndex) {
    readerOptions.enable_prepend_row_index_column(true);
  }

  // Create a hybrid scan reader over all sources of the split
  auto reader = std::make_unique<CudfParquetRowReader::HybridScanReader>(
      std::move(fileMetaDatas_), readerOptions);
  fileMetaDatas_.clear();
  return std::make_unique<CudfParquetRowReader>(
      std::move(reader),
      std::move(readerOptions),
      dataSource_,
      chunkReadLimit_,
      passReadLimit_,
      serializeIoRequests_,
      options.stream,
      options.mr,
      filePath_);
}

} // namespace facebook::velox::cudf_velox::connector::hive
