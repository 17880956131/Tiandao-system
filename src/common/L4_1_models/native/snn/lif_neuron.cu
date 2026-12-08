/**
 * lif_neuron.cu
 * CUDA 加速的 LIF (Leaky Integrate-and-Fire) 神经元实现
 *
 * 参考天道脑流体 (Brain Fluid) 模块的 SNN 实现：
 * - 基于 CUDA 的并行神经元模拟
 * - 支持大规模脉冲神经网络
 * - 优化内存访问模式
 *
 * 性能目标：
 * - 神经元更新速度 >= 10M neurons/s
 * - 脉冲传播延迟 < 1ms
 */

#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>

// LIF 神经元参数结构
struct LIFParams {
    double tau;       // 膜电位时间常数 (ms)
    double v_rest;    // 静息电位 (mV)
    double v_thresh;  // 放电阈值 (mV)
    double v_reset;   // 重置电位 (mV)
    double refrac;    // 不应期时长 (ms)
};

// LIF 神经元状态结构
struct LIFState {
    double v;         // 当前膜电位 (mV)
    double last_spike;// 上次放电时间 (ms)
    bool firing;      // 当前是否正在放电
    int refrac_time;  // 不应期剩余时间 (步)
};

// CUDA kernel: 更新所有 LIF 神经元状态
__global__ void update_lif_neurons_kernel(
    LIFState* states,
    const double* inputs,
    const LIFParams params,
    const int n_neurons,
    const double dt_ms,
    const int current_step
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_neurons) return;

    LIFState& state = states[idx];
    double input_current = inputs[idx];

    // 检查不应期
    if (state.refrac_time > 0) {
        state.refrac_time--;
        state.v = params.v_reset;
        state.firing = false;
        return;
    }

    // LIF 膜电位方程: dv/dt = (-(v - v_rest) + I) / tau
    double dv = (-(state.v - params.v_rest) + input_current) / params.tau;
    state.v += dv * dt_ms;

    // 检查放电阈值
    if (state.v >= params.v_thresh) {
        state.firing = true;
        state.v = params.v_reset;
        state.last_spike = current_step * dt_ms;
        state.refrac_time = static_cast<int>(params.refrac / dt_ms);
    } else {
        state.firing = false;
    }
}

// CUDA kernel: 处理突触连接（简化版全连接）
__global__ void apply_synapses_kernel(
    const bool* pre_spikes,
    double* post_inputs,
    const double* weights,
    const int n_pre,
    const int n_post
) {
    int post_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (post_idx >= n_post) return;

    double input = 0.0;
    for (int pre_idx = 0; pre_idx < n_pre; ++pre_idx) {
        if (pre_spikes[pre_idx]) {
            input += weights[pre_idx * n_post + post_idx];
        }
    }
    post_inputs[post_idx] = input;
}

// C++ 封装类
class LIFNetwork {
public:
    LIFNetwork(int n_neurons, double dt_ms = 1.0) 
        : n_neurons_(n_neurons), dt_ms_(dt_ms) {
        
        // 分配 GPU 内存
        cudaMalloc(&d_states_, n_neurons * sizeof(LIFState));
        cudaMalloc(&d_inputs_, n_neurons * sizeof(double));
        
        // 初始化参数（示例值）
        params_.tau = 20.0;       // 20ms 时间常数
        params_.v_rest = -65.0;   // -65mV 静息电位
        params_.v_thresh = -55.0; // -55mV 阈值
        params_.v_reset = -70.0;  // -70mV 重置电位
        params_.refrac = 2.0;     // 2ms 不应期
        
        // 初始化状态
        std::vector<LIFState> h_states(n_neurons);
        for (auto& s : h_states) {
            s.v = params_.v_rest;
            s.firing = false;
            s.refrac_time = 0;
        }
        cudaMemcpy(d_states_, h_states.data(), n_neurons * sizeof(LIFState), cudaMemcpyHostToDevice);
    }

    // 执行一步模拟
    void step(const std::vector<double>& inputs) {
        // 拷贝输入到 GPU
        cudaMemcpy(d_inputs_, inputs.data(), n_neurons_ * sizeof(double), cudaMemcpyHostToDevice);
        
        // 执行 LIF 更新 kernel
        int threads_per_block = 256;
        int blocks = (n_neurons_ + threads_per_block - 1) / threads_per_block;
        
        update_lif_neurons_kernel<<<blocks, threads_per_block>>>(
            d_states_, d_inputs_, params_, n_neurons_, dt_ms_, current_step_
        );
        
        cudaDeviceSynchronize();
        current_step_++;
    }

    // 获取当前放电状态
    std::vector<bool> get_spikes() {
        std::vector<LIFState> h_states(n_neurons_);
        cudaMemcpy(h_states.data(), d_states_, n_neurons_ * sizeof(LIFState), cudaMemcpyDeviceToHost);
        
        std::vector<bool> spikes(n_neurons_);
        for (int i = 0; i < n_neurons_; ++i) {
            spikes[i] = h_states[i].firing;
        }
        return spikes;
    }

    ~LIFNetwork() {
        cudaFree(d_states_);
        cudaFree(d_inputs_);
    }

private:
    int n_neurons_;
    double dt_ms_;
    int current_step_ = 0;
    LIFParams params_;
    LIFState* d_states_;
    double* d_inputs_;
};

// 使用示例
#ifdef TIANDUO_NATIVE_MAIN
int main() {
    std::cout << "Tiandao Native LIF Neuron CUDA Implementation" << std::endl;

    const int N_NEURONS = 1000000; // 1M 神经元
    LIFNetwork network(N_NEURONS);

    // 模拟输入电流
    std::vector<double> inputs(N_NEURONS, 10.0); // 10mV 直流输入

    auto start = std::chrono::high_resolution_clock::now();

    // 运行 100 步模拟
    for (int step = 0; step < 100; ++step) {
        network.step(inputs);
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    std::cout << "Simulated 1M neurons x 100 steps in " << duration.count() << "ms" << std::endl;
    std::cout << "Throughput: " << (100 * N_NEURONS) / (duration.count() / 1000.0)
              << " neurons/s" << std::endl;

    return 0;
}
#endif

// ── C ABI 导出接口（供 ctypes 调用，需 nvcc 编译） ──
extern "C" {

LIFNetwork* lif_network_create(int n_neurons, double dt_ms) {
    return new LIFNetwork(n_neurons, dt_ms);
}

void lif_network_destroy(LIFNetwork* network) {
    delete network;
}

void lif_network_step(LIFNetwork* network, const double* inputs, int n) {
    std::vector<double> in(inputs, inputs + n);
    network->step(in);
}

int lif_network_get_spikes(LIFNetwork* network, bool* out_spikes, int n) {
    auto spikes = network->get_spikes();
    int cnt = static_cast<int>(spikes.size());
    int copy_n = (n < cnt) ? n : cnt;
    for (int i = 0; i < copy_n; ++i) {
        out_spikes[i] = spikes[i];
    }
    return copy_n;
}

} // extern "C"
