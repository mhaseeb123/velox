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
#include "velox/experimental/cudf/connectors/hive/CudfReader.h"

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::cudf_velox::connector::hive {

std::unique_ptr<CudfReader> createCudfReader(
    const CudfHiveConnectorSplit& split,
    std::shared_ptr<cudf::io::datasource> dataSource,
    const CudfHiveConfig& cudfHiveConfig,
    const config::ConfigBase* sessionProperties) {
  switch (split.fileFormat) {
    case dwio::common::FileFormat::PARQUET:
      return std::make_unique<CudfParquetReader>(
          split, std::move(dataSource), cudfHiveConfig, sessionProperties);
    default:
      VELOX_NYI(
          "File format is not supported by the cuDF reader: {}",
          split.fileFormat);
  }
}

} // namespace facebook::velox::cudf_velox::connector::hive
