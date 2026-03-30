// Run an exported PCB defect detector on images with the ONNX Runtime C++ API.
//
//   ./cpp/detect models/yolo11n_fp32.onnx image1.jpg [image2.jpg ...] [--bench N] [--threads T]
//
// Prints one JSON line per image: {"image": ..., "ms": ..., "detections": [[x1, y1, x2, y2, score, class], ...]}
// The pre- and post-processing mirror src/edgedet/infer.py step by step.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "stb_image.h"

namespace {

constexpr int kSize = 640;          // the network takes 640 x 640 images
constexpr float kConfThr = 0.25f;
constexpr float kIouThr = 0.5f;

struct Detection {
    float x1, y1, x2, y2, score;
    int cls;
};

// Grey image -> float tensor (1, 3, 640, 640) in 0..1, the grey value copied into all three channels.
bool load_image(const std::string& path, std::vector<float>& tensor) {
    int w, h, channels;
    unsigned char* pixels = stbi_load(path.c_str(), &w, &h, &channels, 1);
    if (!pixels) return false;
    if (w != kSize || h != kSize) {
        stbi_image_free(pixels);
        std::fprintf(stderr, "%s: expected %d x %d, got %d x %d\n", path.c_str(), kSize, kSize, w, h);
        return false;
    }
    const std::size_t plane = static_cast<std::size_t>(kSize) * kSize;
    tensor.resize(3 * plane);
    for (std::size_t i = 0; i < plane; ++i) {
        const float v = pixels[i] / 255.0f;
        tensor[i] = tensor[plane + i] = tensor[2 * plane + i] = v;
    }
    stbi_image_free(pixels);
    return true;
}

float iou(const Detection& a, const Detection& b) {
    const float w = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float h = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float inter = w * h;
    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1), area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-9f);
}

// Raw output (1, 4 + classes, anchors), stored channel by channel -> boxes after per-class NMS.
std::vector<Detection> postprocess(const float* out, int channels, int anchors) {
    const int classes = channels - 4;
    std::vector<Detection> candidates;
    for (int a = 0; a < anchors; ++a) {
        int best = 0;
        float score = out[4 * anchors + a];
        for (int c = 1; c < classes; ++c) {
            const float s = out[(4 + c) * anchors + a];
            if (s > score) { score = s; best = c; }
        }
        if (score < kConfThr) continue;
        const float cx = out[a], cy = out[anchors + a], w = out[2 * anchors + a], h = out[3 * anchors + a];
        candidates.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score, best});
    }
    // Greedy NMS: best box first, drop boxes of the same class that overlap a kept one.
    std::sort(candidates.begin(), candidates.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> kept;
    for (const Detection& d : candidates) {
        bool overlaps = false;
        for (const Detection& k : kept) {
            if (k.cls == d.cls && iou(k, d) > kIouThr) { overlaps = true; break; }
        }
        if (!overlaps) kept.push_back(d);
    }
    return kept;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s model.onnx image.jpg [...] [--bench N] [--threads T]\n", argv[0]);
        return 2;
    }
    int bench = 0, threads = 1;
    std::vector<std::string> images;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else images.emplace_back(argv[i]);
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "detect");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    Ort::Session session(env, argv[1], options);

    Ort::AllocatorWithDefaultOptions allocator;
    const std::string input_name = session.GetInputNameAllocated(0, allocator).get();
    const std::string output_name = session.GetOutputNameAllocated(0, allocator).get();
    const char* input_names[] = {input_name.c_str()};
    const char* output_names[] = {output_name.c_str()};
    const std::vector<int64_t> shape = {1, 3, kSize, kSize};
    const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::vector<float> tensor;
    for (const std::string& path : images) {
        if (!load_image(path, tensor)) {
            std::fprintf(stderr, "cannot read %s\n", path.c_str());
            return 1;
        }
        Ort::Value input = Ort::Value::CreateTensor<float>(memory, tensor.data(), tensor.size(),
                                                           shape.data(), shape.size());
        const auto run = [&] { return session.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1); };

        const auto t0 = std::chrono::steady_clock::now();
        auto outputs = run();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        if (bench > 0) {                       // median over N further runs of the network alone
            std::vector<double> times(bench);
            for (double& t : times) {
                const auto s = std::chrono::steady_clock::now();
                run();
                t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
            }
            std::nth_element(times.begin(), times.begin() + bench / 2, times.end());
            ms = times[bench / 2];
        }

        const auto dims = outputs[0].GetTensorTypeAndShapeInfo().GetShape();     // 1, 4 + classes, anchors
        const auto detections = postprocess(outputs[0].GetTensorData<float>(),
                                            static_cast<int>(dims[1]), static_cast<int>(dims[2]));
        std::printf("{\"image\": \"%s\", \"ms\": %.2f, \"detections\": [", path.c_str(), ms);
        for (std::size_t i = 0; i < detections.size(); ++i) {
            const Detection& d = detections[i];
            std::printf("%s[%.1f, %.1f, %.1f, %.1f, %.4f, %d]", i ? ", " : "", d.x1, d.y1, d.x2, d.y2, d.score, d.cls);
        }
        std::printf("]}\n");
    }
    return 0;
}
