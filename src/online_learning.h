#pragma once

#include <windows.h>
#include <array>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cwchar>
#include <mutex>
#include <thread>
#include <string>

namespace aua1 {

constexpr int kLearnWidth = 32;
constexpr int kLearnHeight = 32;
constexpr size_t kLearnBytes = size_t(kLearnWidth) * kLearnHeight * 4;
using LearningFrame = std::array<uint8_t, kLearnBytes>;

struct AdaptiveControls {
    float neuralGain = 1.0f;
    float hudProtection = 0.75f;
    float temporalTrust = 1.0f;
    float residualLimit = 1.0f;
};

// Small weakly-supervised online controller. It learns a per-game mapping from
// image statistics and conservative pseudo-labels to reconstruction controls. It does not
// rewrite the main convolution weights: no HR ground truth is available at runtime.
class OnlineLearner {
    static constexpr int kInputs = 4;
    static constexpr int kOutputs = 4;
    using Model = std::array<std::array<float, kInputs>, kOutputs>;

    static Model initialModel() {
        return Model{{
            {{0.88f, 0.06f, -0.08f, -0.03f}}, // neural residual gain
            {{0.82f, 0.03f, 0.25f, -0.05f}},  // HUD/edge protection
            {{0.80f, 0.02f, -0.02f, -0.45f}}, // temporal trust
            {{0.91f, 0.02f, -0.15f, -0.02f}} // residual cap
        }};
    }

    Model model_ = initialModel();
    std::wstring profilePath_;
    std::thread worker_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    LearningFrame pendingFrame_{};
    bool hasPending_ = false;
    bool stopping_ = false;
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> samples_{0};
    std::atomic<float> neuralGain_{1.0f};
    std::atomic<float> hudProtection_{0.75f};
    std::atomic<float> temporalTrust_{1.0f};
    std::atomic<float> residualLimit_{1.0f};
    std::atomic<float> texture_{0.0f};
    std::atomic<float> hudLike_{0.0f};
    std::atomic<float> motion_{0.0f};

    static float clamp01(float v) { return std::clamp(v, 0.0f, 1.0f); }
    static float clampRange(float v, float lo, float hi) { return std::clamp(v, lo, hi); }

    void loadModel() {
        const Model defaults = initialModel();
        for (int o = 0; o < kOutputs; ++o) {
            for (int i = 0; i < kInputs; ++i) {
                wchar_t key[16]{}, defaultValue[64]{}, value[64]{};
                swprintf_s(key, L"W%d%d", o, i);
                swprintf_s(defaultValue, L"%.7f", defaults[o][i]);
                GetPrivateProfileStringW(L"OnlineModel", key, defaultValue, value, 64, profilePath_.c_str());
                wchar_t* end = nullptr;
                const float parsed = std::wcstof(value, &end);
                model_[o][i] = (end != value && std::isfinite(parsed))
                    ? clampRange(parsed, -2.0f, 2.0f) : defaults[o][i];
            }
        }
    }

    void saveModel() const {
        if (profilePath_.empty()) return;
        WritePrivateProfileStringW(L"OnlineModel", L"Version", L"1", profilePath_.c_str());
        for (int o = 0; o < kOutputs; ++o) {
            for (int i = 0; i < kInputs; ++i) {
                wchar_t key[16]{}, value[64]{};
                swprintf_s(key, L"W%d%d", o, i);
                swprintf_s(value, L"%.7f", model_[o][i]);
                WritePrivateProfileStringW(L"OnlineModel", key, value, profilePath_.c_str());
            }
        }
    }

    static void extractFeatures(const LearningFrame& frame,
                                const std::array<float, kLearnWidth * kLearnHeight>* previous,
                                std::array<float, kLearnWidth * kLearnHeight>& luminance,
                                float& texture, float& hud, float& motion) {
        for (int y = 0; y < kLearnHeight; ++y) {
            for (int x = 0; x < kLearnWidth; ++x) {
                const size_t p = (size_t(y) * kLearnWidth + x) * 4;
                // The staging texture is RGBA8. Luma is enough for the tiny controller.
                luminance[size_t(y) * kLearnWidth + x] =
                    (0.299f * frame[p + 0] + 0.587f * frame[p + 1] + 0.114f * frame[p + 2]) / 255.0f;
            }
        }

        float edgeSum = 0.0f;
        int edgeCount = 0;
        int borderLineCount = 0;
        int borderEdgeCount = 0;
        float motionSum = 0.0f;
        for (int y = 1; y < kLearnHeight - 1; ++y) {
            for (int x = 1; x < kLearnWidth - 1; ++x) {
                const size_t p = size_t(y) * kLearnWidth + x;
                const float gx = std::abs(luminance[p + 1] - luminance[p - 1]);
                const float gy = std::abs(luminance[p + kLearnWidth] - luminance[p - kLearnWidth]);
                const float edge = std::min(1.0f, gx + gy);
                edgeSum += edge;
                if (edge > 0.055f) {
                    ++edgeCount;
                    const bool border = x < 6 || x >= kLearnWidth - 6 || y < 5 || y >= kLearnHeight - 5;
                    if (border) {
                        ++borderEdgeCount;
                        const float orientation = std::abs(gx - gy) / (gx + gy + 0.01f);
                        if (orientation > 0.30f) ++borderLineCount;
                    }
                }
                if (previous) motionSum += std::abs(luminance[p] - (*previous)[p]);
            }
        }
        constexpr float invPixels = 1.0f / float((kLearnWidth - 2) * (kLearnHeight - 2));
        texture = clamp01(edgeSum * invPixels * 3.2f);
        const float borderRatio = borderEdgeCount > 0
            ? float(borderLineCount) / float(borderEdgeCount) : 0.0f;
        const float borderCoverage = float(borderEdgeCount) / float(std::max(1, edgeCount));
        hud = clamp01((borderCoverage * 0.75f + borderRatio * 0.25f - 0.28f) * 2.2f);
        motion = previous ? clamp01((motionSum * invPixels) * 5.0f) : 0.0f;
    }

    void process(const LearningFrame& frame,
                 std::array<float, kLearnWidth * kLearnHeight>& previous,
                 bool& hasPrevious) {
        std::array<float, kLearnWidth * kLearnHeight> luminance{};
        float texture = 0.0f, hud = 0.0f, motion = 0.0f;
        extractFeatures(frame, hasPrevious ? &previous : nullptr, luminance, texture, hud, motion);
        previous = luminance;
        hasPrevious = true;

        // A scene cut should reduce temporal trust immediately, not contaminate the profile.
        const std::array<float, kInputs> x{{1.0f, texture, hud, motion}};
        const std::array<float, kOutputs> target{{
            clampRange(0.82f + 0.22f * texture - 0.18f * hud, 0.70f, 1.08f),
            clampRange(0.78f + 0.48f * hud, 0.72f, 1.28f),
            clampRange(0.92f - 0.85f * motion, 0.20f, 0.92f),
            clampRange(0.95f - 0.30f * hud + 0.06f * texture, 0.62f, 1.00f)
        }};

        // Online SGD with a small learning rate. Targets are weak labels derived from
        // conservative image-structure rules, not unavailable native-resolution truth.
        constexpr float learningRate = 0.012f;
        for (int o = 0; o < kOutputs; ++o) {
            float prediction = 0.0f;
            for (int i = 0; i < kInputs; ++i) prediction += model_[o][i] * x[i];
            const float error = target[o] - prediction;
            for (int i = 0; i < kInputs; ++i)
                model_[o][i] = clampRange(model_[o][i] + learningRate * error * x[i], -2.0f, 2.0f);
        }

        std::array<float, kOutputs> predicted{};
        for (int o = 0; o < kOutputs; ++o)
            for (int i = 0; i < kInputs; ++i) predicted[o] += model_[o][i] * x[i];

        const float gain = clampRange(predicted[0], 0.70f, 1.08f);
        const float hudGuard = clampRange(predicted[1], 0.72f, 1.28f);
        const float temporal = clampRange(predicted[2], 0.20f, 0.92f);
        const float cap = clampRange(predicted[3], 0.62f, 1.00f);
        constexpr float adaptationSmoothing = 0.075f;
        auto smooth = [=](std::atomic<float>& value, float next) {
            const float old = value.load(std::memory_order_relaxed);
            value.store(old + adaptationSmoothing * (next - old), std::memory_order_relaxed);
        };
        smooth(neuralGain_, gain);
        smooth(hudProtection_, hudGuard);
        smooth(temporalTrust_, temporal);
        smooth(residualLimit_, cap);
        texture_.store(texture, std::memory_order_relaxed);
        hudLike_.store(hud, std::memory_order_relaxed);
        motion_.store(motion, std::memory_order_relaxed);
        samples_.fetch_add(1, std::memory_order_relaxed);
    }

    void run() {
        std::array<float, kLearnWidth * kLearnHeight> previous{};
        bool hasPrevious = false;
        for (;;) {
            LearningFrame frame{};
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return stopping_ || hasPending_; });
                if (stopping_) break;
                frame = pendingFrame_;
                hasPending_ = false;
            }
            process(frame, previous, hasPrevious);
        }
    }

public:
    OnlineLearner() = default;
    OnlineLearner(const OnlineLearner&) = delete;
    OnlineLearner& operator=(const OnlineLearner&) = delete;
    ~OnlineLearner() { stop(); }

    bool start(const std::wstring& profilePath) {
        if (running_.load(std::memory_order_acquire)) return true;
        profilePath_ = profilePath;
        model_ = initialModel();
        loadModel();
        samples_.store(0, std::memory_order_relaxed);
        texture_.store(0.0f, std::memory_order_relaxed);
        hudLike_.store(0.0f, std::memory_order_relaxed);
        motion_.store(0.0f, std::memory_order_relaxed);
        neuralGain_.store(1.0f, std::memory_order_relaxed);
        hudProtection_.store(0.75f, std::memory_order_relaxed);
        temporalTrust_.store(1.0f, std::memory_order_relaxed);
        residualLimit_.store(1.0f, std::memory_order_relaxed);
        {
            std::lock_guard lock(mutex_);
            stopping_ = false;
            hasPending_ = false;
        }
        running_.store(true, std::memory_order_release);
        try { worker_ = std::thread([this] { run(); }); }
        catch (...) { running_.store(false, std::memory_order_release); return false; }
        return true;
    }

    void stop() {
        if (!running_.load(std::memory_order_acquire)) return;
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
            hasPending_ = false;
        }
        cv_.notify_one();
        if (worker_.joinable()) worker_.join();
        saveModel();
        running_.store(false, std::memory_order_release);
    }

    bool running() const { return running_.load(std::memory_order_acquire); }

    void submit(const LearningFrame& frame) {
        if (!running()) return;
        {
            std::lock_guard lock(mutex_);
            pendingFrame_ = frame; // bounded queue: keep only the newest observation
            hasPending_ = true;
        }
        cv_.notify_one();
    }

    AdaptiveControls controls() const {
        return {
            neuralGain_.load(std::memory_order_relaxed),
            hudProtection_.load(std::memory_order_relaxed),
            temporalTrust_.load(std::memory_order_relaxed),
            residualLimit_.load(std::memory_order_relaxed)
        };
    }

    uint64_t samples() const { return samples_.load(std::memory_order_relaxed); }
    float texture() const { return texture_.load(std::memory_order_relaxed); }
    float hudLike() const { return hudLike_.load(std::memory_order_relaxed); }
    float motion() const { return motion_.load(std::memory_order_relaxed); }
};

} // namespace aua1
