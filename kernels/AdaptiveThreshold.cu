#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <chrono>
#include <nvtx3/nvToolsExt.h>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

const uint32_t COLOR_GREEN = 0xFF00FF00;
const uint32_t COLOR_RED   = 0xFFFF0000;
const uint32_t COLOR_BLUE  = 0xFF0000FF;

// Funkcje do NVTX
void pushRange(const char* label, uint32_t color) {
    nvtxEventAttributes_t eventAttrib = {0};
    eventAttrib.version = NVTX_VERSION;
    eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    eventAttrib.colorType = NVTX_COLOR_ARGB;
    eventAttrib.color = color;
    eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;
    eventAttrib.message.ascii = label;
    nvtxRangePushEx(&eventAttrib);
}

void popRange() {
    nvtxRangePop();
}

// Funkcja pomocnicza
__device__ int clamp(int value, int minVal, int maxVal) {
    if (value < minVal) return minVal;
    if (value > maxVal) return maxVal;
    return value;
}

template <int BLOCK_W, int RADIUS>
__global__ void adaptiveThreshold(const unsigned char* d_in, unsigned char* d_out, 
                                        int width, int height, int C) {
    // Definicja shared memory
    const int SMD = BLOCK_W + 2 * RADIUS;
    __shared__ unsigned char sm[SMD * SMD];

    int globalBlockX = blockIdx.x * blockDim.x - RADIUS;
    int globalBlockY = blockIdx.y * blockDim.y - RADIUS;

    // Linearyzacja watkow 
    int tid = threadIdx.y * blockDim.x + threadIdx.x; 
    int numThreads = blockDim.x * blockDim.y;

    // Ładowanie danych z obrazu do shared mem
    for (int i = tid; i < SMD * SMD; i += numThreads) {
        // zamiana indeksu 1D na wspolrzedne 2D
        int sm_y = i / SMD;
        int sm_x = i % SMD;

        // przeliczenie na wspolrzedne globalne obrazu
        int global_x = clamp(globalBlockX + sm_x, 0, width - 1);
        int global_y = clamp(globalBlockY + sm_y, 0, height - 1);

        sm[i] = d_in[global_y * width + global_x];
    }

    __syncthreads();

    // Wspolrzedne watku w obrazie
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int suma = 0;
        
        //Nasza pozycja wewnatrz Shared Memory
        int local_x = threadIdx.x + RADIUS;
        int local_y = threadIdx.y + RADIUS;

        // Pętla liczaca sume
        for (int dy = -RADIUS; dy <= RADIUS; ++dy) {
            for (int dx = -RADIUS; dx <= RADIUS; ++dx) {
                suma += sm[(local_y + dy) * SMD + (local_x + dx)];
            }
        }

        int count = (2 * RADIUS + 1) * (2 * RADIUS + 1);
        int mean = suma / count;

        // Progowanie
        unsigned char pixelVal = sm[local_y * SMD + local_x];
        if (pixelVal > (mean - C)) {
            d_out[y * width + x] = 255;
        } else {
            d_out[y * width + x] = 0;
        }
    }
}

int main() {
    // konfiguracja i wczytywanie
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);

    std::string imagePath = "artifacts/crossword.jpg"; 
    cv::Mat h_img = cv::imread(imagePath, cv::IMREAD_COLOR);

    int width = h_img.cols;
    int height = h_img.rows;
    int numPixels = width * height;
    std::cout << "Obraz wczytany: " << width << "x" << height << std::endl;
    
    size_t inputSize = width * height * 3 * sizeof(unsigned char);
    cudaHostRegister(h_img.data, inputSize, cudaHostRegisterDefault);

    thrust::device_vector<uchar3> d_in_rgb( (uchar3*)h_img.data, (uchar3*)h_img.data + numPixels);
    thrust::device_vector<unsigned char> d_out(numPixels);
    thrust::device_vector<unsigned char> d_in(numPixels);
    
    cv::Mat h_result_cpu;
    cv::Mat h_gray_cpu;

    // Parametry algorytmu
    const int BLOCK_SIZE = 16;
    const int R_VAL = 7;
    int C_param = 5;
    int openCV_BlockSize = 2 * R_VAL + 1;
    
    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                  (height + blockSize.y - 1) / blockSize.y);

    cv::cvtColor(h_img, h_gray_cpu, cv::COLOR_BGR2GRAY); // do algorytmu CPU

    thrust::transform(d_in_rgb.begin(), d_in_rgb.end(), d_in.begin(),
        [] __device__ (const uchar3& p) {
            return (unsigned char)(0.114f * p.x + 0.587f * p.y + 0.299f * p.z);
        }
    );

    // Transfer
    
    pushRange("Memory Transfer", COLOR_BLUE);

    // Pobieramy wskazniki
    unsigned char* raw_in = thrust::raw_pointer_cast(d_in.data());
    unsigned char* raw_out = thrust::raw_pointer_cast(d_out.data());

    popRange();
    
    // algorytm CPU

    std::cout << "Start CPU" << std::endl;

    
    pushRange("CPU", COLOR_GREEN);

    auto cpu_start = std::chrono::high_resolution_clock::now();
    cv::adaptiveThreshold(h_gray_cpu, h_result_cpu, 255, 
                          cv::ADAPTIVE_THRESH_MEAN_C, 
                          cv::THRESH_BINARY, 
                          openCV_BlockSize, C_param);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    
    popRange();

    std::chrono::duration<double, std::milli> cpu_duration = cpu_end - cpu_start;

    // algorytm GPU 

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    std::cout << "Start GPU" << std::endl;

    pushRange("GPU", COLOR_RED);
    cudaEventRecord(start);

    //Uruchomienie kernela
    adaptiveThreshold<BLOCK_SIZE, R_VAL><<<gridSize, blockSize>>>(
        raw_in, raw_out, width, height, C_param
    );

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    // Znacznik stop: GPU
    popRange();

    float gpu_milliseconds = 0;
    cudaEventElapsedTime(&gpu_milliseconds, start, stop);

    // Pobieranie wyniku
    pushRange("Memory Transfer", COLOR_BLUE);

    cv::Mat h_result_gpu(height, width, CV_8UC1);

    size_t outputSize = width * height * sizeof(unsigned char);
    cudaHostRegister(h_result_gpu.data, outputSize, cudaHostRegisterDefault);

    thrust::copy(d_out.begin(), d_out.end(), h_result_gpu.data);

    popRange();

    // Wyswietlanie
    std::cout << "czas CPU: " << cpu_duration.count() << " ms" << std::endl;
    std::cout << "czas GPU: " << gpu_milliseconds << " ms" << std::endl;
    std::cout << "GPU " << cpu_duration.count() / gpu_milliseconds << " razy szybsze od CPU" << std::endl;

    cv::imshow("orginalny obraz", h_img);
    cv::imshow("wyjscie", h_result_gpu);

    cv::imwrite("result.jpg", h_result_gpu);

    cv::waitKey(0);

    cudaHostUnregister(h_img.data);
    cudaHostUnregister(h_result_gpu.data);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}