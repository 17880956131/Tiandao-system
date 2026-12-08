/**
 * frame_encoder.cc
 * C++ 加速的视觉帧编码器
 *
 * 参考 Colibri-main C 层视觉处理设计：
 * - 零拷贝帧提取
 * - 高效像素格式转换
 * - 共享内存队列支持
 *
 * 性能目标：
 * - 帧率 >= 120fps (vs Python 30fps)
 * - 延迟 < 5ms
 */

#include <iostream>
#include <vector>
#include <cstring>
#include <chrono>

namespace tiandao {
namespace native {
namespace vision {

// 帧结构定义
struct Frame {
    uint8_t* data;
    int width;
    int height;
    int channels;
    uint64_t timestamp;
};

// 零拷贝帧提取器
class FrameExtractor {
public:
    FrameExtractor(int buffer_size = 1000) 
        : buffer_size_(buffer_size), 
          write_pos_(0), 
          read_pos_(0) {
        // 预分配帧缓冲区
        frames_.reserve(buffer_size);
    }

    // 写入新帧（生产者）
    bool write_frame(const uint8_t* data, int width, int height, int channels) {
        if (frames_.size() < buffer_size_) {
            Frame frame;
            frame.width = width;
            frame.height = height;
            frame.channels = channels;
            frame.timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()
            ).count();
            
            // 深拷贝数据（实际生产可用共享内存）
            size_t data_size = width * height * channels;
            frame.data = new uint8_t[data_size];
            std::memcpy(frame.data, data, data_size);
            
            frames_.push_back(frame);
            return true;
        }
        return false; // 缓冲区满
    }

    // 读取旧帧（消费者）
    Frame* read_oldest_frame() {
        if (!frames_.empty()) {
            return &frames_.front();
        }
        return nullptr;
    }

    // 丢弃最旧帧
    void drop_oldest() {
        if (!frames_.empty()) {
            delete[] frames_.front().data;
            frames_.erase(frames_.begin());
        }
    }

    int get_frame_count() const { return frames_.size(); }

    ~FrameExtractor() {
        for (auto& frame : frames_) {
            delete[] frame.data;
        }
    }

private:
    int buffer_size_;
    int write_pos_;
    int read_pos_;
    std::vector<Frame> frames_;
};

} // namespace vision
} // namespace native
} // namespace tiandao

// ── C ABI 导出接口（供 ctypes 调用） ──
extern "C" {

using tiandao::native::vision::FrameExtractor;

// 创建帧提取器
FrameExtractor* frame_extractor_create(int buffer_size) {
    return new FrameExtractor(buffer_size);
}

// 销毁帧提取器
void frame_extractor_destroy(FrameExtractor* extractor) {
    delete extractor;
}

// 写入帧（数据由调用方管理，内部深拷贝）
int frame_extractor_write(FrameExtractor* extractor,
                          const uint8_t* data,
                          int width, int height, int channels) {
    return extractor->write_frame(data, width, height, channels) ? 1 : 0;
}

// 读取最旧帧的元数据（数据指针由内部管理，调用方不得释放）
int frame_extractor_read_oldest(FrameExtractor* extractor,
                                uint8_t** out_data,
                                int* out_width, int* out_height,
                                int* out_channels, uint64_t* out_timestamp) {
    auto* frame = extractor->read_oldest_frame();
    if (!frame) return 0;
    *out_data = frame->data;
    *out_width = frame->width;
    *out_height = frame->height;
    *out_channels = frame->channels;
    *out_timestamp = frame->timestamp;
    return 1;
}

// 丢弃最旧帧
void frame_extractor_drop_oldest(FrameExtractor* extractor) {
    extractor->drop_oldest();
}

// 获取当前帧数
int frame_extractor_count(FrameExtractor* extractor) {
    return extractor->get_frame_count();
}

} // extern "C"

// ── 仅在独立编译为可执行文件时启用 main ──
#ifdef TIANDUO_NATIVE_MAIN
int main() {
    std::cout << "Tiandao Native Vision Frame Encoder" << std::endl;
    FrameExtractor extractor(100);
    for (int i = 0; i < 10; ++i) {
        std::vector<uint8_t> dummy_data(640 * 480 * 3, 128);
        extractor.write_frame(dummy_data.data(), 640, 480, 3);
    }
    std::cout << "Frames in buffer: " << extractor.get_frame_count() << std::endl;
    return 0;
}
#endif
