# CUDA-Based Batch Image Processing Using GPU

## Project Description
This project uses CUDA programming to process multiple images using GPU computing.

The project converts 100 RGB images into grayscale images using a CUDA kernel.

## Technologies Used
- CUDA C++
- NVIDIA Tesla T4 GPU
- Google Colab
- Python
- Pillow

## Working
1. Load 100 RGB images.
2. Transfer image data from CPU memory to GPU memory.
3. Execute a CUDA grayscale conversion kernel.
4. Transfer processed images back to CPU.
5. Save the grayscale images.

## Results
- Total input images: 100
- Total output images: 100
- Image resolution: 512 x 384
- Processing: GPU-based grayscale conversion

## Output
See `cuda_image_comparison.png` for the original and grayscale image comparison.

## How to Compile
nvcc -O2 src/batch_grayscale.cu -o bin/batch_grayscale

## How to Run
./bin/batch_grayscale
