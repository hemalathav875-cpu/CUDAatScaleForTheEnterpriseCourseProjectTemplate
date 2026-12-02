#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) \
{ \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl; \
        exit(1); \
    } \
}

__global__ void grayscale(unsigned char *img, int pixels)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < pixels)
    {
        int index = i * 3;

        unsigned char r = img[index];
        unsigned char g = img[index + 1];
        unsigned char b = img[index + 2];

        unsigned char gray = (unsigned char)(
            0.299f * r + 0.587f * g + 0.114f * b
        );

        img[index] = gray;
        img[index + 1] = gray;
        img[index + 2] = gray;
    }
}

int main()
{
    const int width = 512;
    const int height = 384;
    const int pixels = width * height;
    const int bytes = pixels * 3;
    const int totalImages = 100;

    unsigned char *d_image;
    CHECK(cudaMalloc(&d_image, bytes));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));

    for (int i = 0; i < totalImages; i++)
    {
        char inputName[100], outputName[100];

        sprintf(inputName, "data/input/image_%03d.ppm", i);
        sprintf(outputName, "data/output/gray_%03d.ppm", i);

        FILE *input = fopen(inputName, "rb");

        if (!input)
        {
            std::cerr << "Cannot open " << inputName << std::endl;
            return 1;
        }

        char magic[3];
        int w, h, maxval;

        if (fscanf(input, "%2s%d%d%d", magic, &w, &h, &maxval) != 4 ||
            magic[0] != 'P' || magic[1] != '6' ||
            w != width || h != height || maxval != 255)
        {
            std::cerr << "Invalid image: " << inputName << std::endl;
            fclose(input);
            return 1;
        }

        fgetc(input);

        std::vector<unsigned char> hostImage(bytes);

        if (fread(hostImage.data(), 1, bytes, input) != (size_t)bytes)
        {
            std::cerr << "Error reading " << inputName << std::endl;
            fclose(input);
            return 1;
        }

        fclose(input);

        CHECK(cudaMemcpy(d_image, hostImage.data(), bytes,
                         cudaMemcpyHostToDevice));

        int threads = 256;
        int blocks = (pixels + threads - 1) / threads;

        grayscale<<<blocks, threads>>>(d_image, pixels);
        CHECK(cudaGetLastError());

        CHECK(cudaMemcpy(hostImage.data(), d_image, bytes,
                         cudaMemcpyDeviceToHost));

        FILE *output = fopen(outputName, "wb");

        if (!output)
        {
            std::cerr << "Cannot save " << outputName << std::endl;
            return 1;
        }

        fprintf(output, "P6\n%d %d\n255\n", width, height);
        fwrite(hostImage.data(), 1, bytes, output);
        fclose(output);

        std::cout << "Processed image " << i + 1
                  << "/" << totalImages << std::endl;
    }

    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));

    std::cout << "\nAll " << totalImages
              << " images processed successfully!" << std::endl;

    std::cout << "GPU processing time: "
              << milliseconds << " ms" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_image);

    return 0;
}
