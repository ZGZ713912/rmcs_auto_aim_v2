#include "module/detector/armor_detection.hpp"

#include <chrono>
#include <iostream>

#include <opencv2/imgcodecs.hpp>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: qnn_detector_smoke detector.yaml model.onnx image.jpg\n";
        return 2;
    }
    try {
        auto config                  = YAML::LoadFile(argv[1]);
        config["model_location"]     = argv[2];
        config["qnn_profile_prefix"] = "rmcs-qnn-profile";
        auto detector                = rmcs::detector::ArmorDetection { };
        if (const auto result = detector.initialize(config); !result) {
            std::cerr << result.error() << '\n';
            return 1;
        }
        const auto image = cv::imread(argv[3]);
        if (image.empty()) return 2;
        for (int i = 0; i < 10; ++i)
            detector.sync_detect(image);
        const auto start = std::chrono::steady_clock::now();
        auto detected    = rmcs::Armor2ds { };
        for (int i = 0; i < 100; ++i)
            detected = detector.sync_detect(image);
        const auto elapsed =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count()
            / 100.;
        std::cout << "mean_pipeline_ms " << elapsed << "\ndetections " << detected.size() << '\n';
        for (const auto& armor : detected) {
            std::cout << "armor " << armor.confidence << ' ' << rmcs::get_enum_name(armor.color)
                      << ' ' << rmcs::get_enum_name(armor.genre);
            for (const auto& point : armor.points())
                std::cout << ' ' << point.x << ' ' << point.y;
            std::cout << '\n';
        }
        if (!detector.sync_detect(cv::Mat { }).empty()) return 1;
        if (detected.empty()) return 1;
        config["infer_device"] = "CPU";
        if (detector.initialize(config)) return 1;
        if (!detector.sync_detect(image).empty()) return 1;
        std::cout << "empty_input_and_invalid_reinitialize_passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
