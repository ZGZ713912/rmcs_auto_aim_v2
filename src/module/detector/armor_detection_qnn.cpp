#include "armor_detection.hpp"

#include "utility/math/sigmoid.hpp"
#include "utility/robot/id.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#include <onnxruntime_cxx_api.h>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

using namespace rmcs;
using namespace rmcs::detector;

struct ArmorDetection::Impl {
    Ort::Env environment { ORT_LOGGING_LEVEL_WARNING, "rmcs_auto_aim" };
    std::unique_ptr<Ort::Session> session;
    std::string input_name;
    std::array<std::string, 3> output_names;

    bool use_roi_segment  = false;
    int roi_rows          = 640;
    int roi_cols          = 640;
    float min_confidence  = 0.5f;
    float score_threshold = 0.7f;
    float nms_threshold   = 0.3f;

    auto configure(const YAML::Node& config) noexcept -> std::expected<void, std::string> {
        try {
            session.reset();
            const auto model    = config["model_location"].as<std::string>();
            const auto filename = std::filesystem::path { model }.filename().string();
            if (filename != "shenzhen-0526-htp.w8a16.onnx"
                && filename != "shenzhen-0526-htp.w8a8.onnx") {
                throw std::runtime_error("QNN requires the exported Shenzhen 0526 raw-head model");
            }
            if (config["infer_device"].as<std::string>() != "QNN") {
                throw std::runtime_error("QNN build requires detector.infer_device: QNN");
            }
            if (config["input_rows"].as<int>() != 640 || config["input_cols"].as<int>() != 640) {
                throw std::runtime_error("QNN model requires 640x640 input");
            }
            use_roi_segment = config["use_roi_segment"].as<bool>();
            roi_rows        = config["roi_rows"].as<int>();
            roi_cols        = config["roi_cols"].as<int>();
            min_confidence  = config["min_confidence"].as<float>();
            score_threshold = config["score_threshold"].as<float>();
            nms_threshold   = config["nms_threshold"].as<float>();
            if (roi_rows <= 0 || roi_cols <= 0 || !std::isfinite(min_confidence)
                || !std::isfinite(score_threshold) || !std::isfinite(nms_threshold)
                || min_confidence < 0 || min_confidence > 1 || score_threshold < 0
                || score_threshold > 1 || nms_threshold < 0 || nms_threshold > 1) {
                throw std::runtime_error("Invalid QNN detector thresholds or ROI");
            }
            auto options = Ort::SessionOptions { };
            options.SetIntraOpNumThreads(2);
            options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
            const auto backend = config["qnn_backend_path"].as<std::string>("libQnnHtp.so");
            // Never accept a CPU/GPU QNN backend as an NPU configuration.
            if (std::filesystem::path { backend }.filename() != "libQnnHtp.so") {
                throw std::runtime_error("qnn_backend_path must select libQnnHtp.so");
            }
            options.AppendExecutionProvider("QNN",
                {
                    { "backend_path", backend },
                    { "htp_performance_mode", "burst" },
                });
            if (const auto profile = config["qnn_profile_prefix"]; profile) {
                const auto prefix = profile.as<std::string>();
                if (!prefix.empty()) options.EnableProfiling(prefix.c_str());
            }
            auto candidate = std::make_unique<Ort::Session>(environment, model.c_str(), options);
            if (candidate->GetInputCount() != 1 || candidate->GetOutputCount() != 3) {
                throw std::runtime_error("QNN model must have one input and three raw heads");
            }
            const auto input_info = candidate->GetInputTypeInfo(0);
            const auto input      = input_info.GetTensorTypeAndShapeInfo();
            if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                || input.GetShape() != std::vector<int64_t> { 1, 3, 640, 640 }) {
                throw std::runtime_error("Unexpected QNN input shape/type");
            }
            auto allocator = Ort::AllocatorWithDefaultOptions { };
            input_name     = candidate->GetInputNameAllocated(0, allocator).get();
            for (std::size_t head = 0; head < 3; ++head) {
                const auto size = int64_t { 80 } >> head;
                const auto type = candidate->GetOutputTypeInfo(head);
                const auto info = type.GetTensorTypeAndShapeInfo();
                if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                    || info.GetShape() != std::vector<int64_t> { 1, 66, size, size }) {
                    throw std::runtime_error("Unexpected QNN head shape/type/order");
                }
                output_names[head] = candidate->GetOutputNameAllocated(head, allocator).get();
            }
            session = std::move(candidate);
            return { };
        } catch (const std::exception& error) {
            return std::unexpected { std::string { "Failed to initialize QNN detector: " }
                + error.what() };
        }
    }

    auto detect(const cv::Mat& image) -> Armor2ds {
        if (!session || image.empty() || image.type() != CV_8UC3) return { };
        auto source = image;
        auto offset = cv::Point2f { };
        if (use_roi_segment) {
            if (roi_rows > image.rows || roi_cols > image.cols) return { };
            const auto x = (image.cols - roi_cols) / 2;
            const auto y = (image.rows - roi_rows) / 2;
            source       = image(cv::Rect { x, y, roi_cols, roi_rows });
            offset       = { static_cast<float>(x), static_cast<float>(y) };
        }
        const auto scale = std::min(
            640.f / static_cast<float>(source.cols), 640.f / static_cast<float>(source.rows));
        const auto width  = static_cast<int>(static_cast<float>(source.cols) * scale);
        const auto height = static_cast<int>(static_cast<float>(source.rows) * scale);
        cv::Mat canvas    = cv::Mat::zeros(640, 640, CV_8UC3);
        cv::resize(source, canvas(cv::Rect { 0, 0, width, height }), { width, height });
        auto blob = cv::Mat { };
        cv::dnn::blobFromImage(canvas, blob, 1. / 255., { 640, 640 }, { }, true, false);
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        constexpr std::array<int64_t, 4> shape { 1, 3, 640, 640 };
        auto tensor = Ort::Value::CreateTensor<float>(
            memory, blob.ptr<float>(), blob.total(), shape.data(), shape.size());
        const std::array names { input_name.c_str() };
        const std::array outputs { output_names[0].c_str(), output_names[1].c_str(),
            output_names[2].c_str() };
        auto results = session->Run(
            Ort::RunOptions { nullptr }, names.data(), &tensor, 1, outputs.data(), outputs.size());

        const std::array<std::array<cv::Point2f, 3>, 3> anchors { {
            { cv::Point2f { 10, 13 }, { 16, 30 }, { 33, 23 } },
            { cv::Point2f { 30, 61 }, { 62, 45 }, { 59, 119 } },
            { cv::Point2f { 116, 90 }, { 156, 198 }, { 373, 326 } },
        } };
        constexpr std::array colors { ArmorColor::BLUE, ArmorColor::RED, ArmorColor::DARK,
            ArmorColor::MIX };
        // Match InferResultAdapter's tie order, including UNKNOWN's zero logit.
        constexpr std::array genres { ArmorGenre::UNKNOWN, ArmorGenre::HERO, ArmorGenre::ENGINEER,
            ArmorGenre::INFANTRY_3, ArmorGenre::INFANTRY_4, ArmorGenre::INFANTRY_5,
            ArmorGenre::SENTRY, ArmorGenre::OUTPOST, ArmorGenre::BASE, ArmorGenre::BASE };
        constexpr std::array genre_channels { -1, 14, 15, 16, 17, 18, 13, 19, 20, 21 };
        auto candidates = Armor2ds { };
        auto boxes      = std::vector<cv::Rect> { };
        auto scores     = std::vector<float> { };
        for (std::size_t head = 0; head < 3; ++head) {
            const auto size   = 80 >> head;
            const auto area   = size * size;
            const auto stride = 8 << head;
            const auto* data  = results[head].GetTensorData<float>();
            for (int anchor = 0; anchor < 3; ++anchor) {
                for (int cell = 0; cell < area; ++cell) {
                    const auto grid_x = (cell % size) * stride;
                    const auto grid_y = (cell / size) * stride;
                    const auto at = [&](int channel) {
                        return data[(anchor * 22 + channel) * area + cell];
                    };
                    const auto confidence = util::sigmoid(at(8));
                    if (!std::isfinite(confidence) || confidence <= min_confidence) continue;
                    auto armor       = Armor2d { };
                    armor.confidence = confidence;
                    std::array<float, 4> color_scores { at(9), at(10), at(11), at(12) };
                    // The existing adapter prefers RED over BLUE on an exact tie.
                    armor.color = colors[std::max_element(color_scores.begin(), color_scores.end())
                        - color_scores.begin()];
                    if (at(9) == at(10) && at(10) >= at(11) && at(10) >= at(12))
                        armor.color = ArmorColor::RED;
                    auto genre_score = 0.f;
                    armor.genre      = ArmorGenre::UNKNOWN;
                    for (std::size_t index = 1; index < genres.size(); ++index) {
                        if (at(genre_channels[index]) > genre_score) {
                            genre_score = at(genre_channels[index]);
                            armor.genre = genres[index];
                        }
                    }
                    armor.shape = DeviceIds::kLargeArmor().contains(armor.genre)
                        ? ArmorShape::LARGE
                        : ArmorShape::SMALL;
                    const std::array points { &armor.tl, &armor.bl, &armor.br, &armor.tr };
                    auto valid = true;
                    for (int corner = 0; corner < 4; ++corner) {
                        const auto x = at(corner * 2) * anchors[head][anchor].x
                            + static_cast<float>(grid_x);
                        const auto y = at(corner * 2 + 1) * anchors[head][anchor].y
                            + static_cast<float>(grid_y);
                        valid = valid && std::isfinite(x) && std::isfinite(y) && std::abs(x) < 1e6f
                            && std::abs(y) < 1e6f;
                        *points[corner] = { x, y };
                    }
                    if (!valid) continue;
                    auto lo = armor.tl;
                    auto hi = armor.tl;
                    for (const auto* point : points) {
                        lo.x = std::min(lo.x, point->x);
                        lo.y = std::min(lo.y, point->y);
                        hi.x = std::max(hi.x, point->x);
                        hi.y = std::max(hi.y, point->y);
                    }
                    boxes.emplace_back(static_cast<int>(lo.x), static_cast<int>(lo.y),
                        static_cast<int>(hi.x - lo.x), static_cast<int>(hi.y - lo.y));
                    for (auto* point : points)
                        *point = *point / scale + offset;
                    armor.center = (armor.tl + armor.tr + armor.br + armor.bl) * 0.25f;
                    candidates.push_back(armor);
                    scores.push_back(confidence);
                }
            }
        }
        auto kept = std::vector<int> { };
        cv::dnn::NMSBoxes(boxes, scores, score_threshold, nms_threshold, kept);
        auto detected = Armor2ds { };
        for (const auto index : kept)
            detected.push_back(candidates[index]);
        return detected;
    }

    auto sync_detect(const cv::Mat& image) noexcept -> Armor2ds {
        try {
            return detect(image);
        } catch (const std::exception& error) {
            // Never reuse stale detections or fall back to a different backend.
            std::cerr << "QNN detection failed: " << error.what() << '\n';
            return { };
        }
    }
};

auto ArmorDetection::initialize(const YAML::Node& config) noexcept
    -> std::expected<void, std::string> {
    return pimpl->configure(config);
}

auto ArmorDetection::sync_detect(const cv::Mat& image) noexcept -> std::vector<Armor2d> {
    return pimpl->sync_detect(image);
}

ArmorDetection::ArmorDetection() noexcept
    : pimpl { std::make_unique<Impl>() } { }

ArmorDetection::~ArmorDetection() noexcept = default;
