#include <iostream>
#include <fstream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <SDL3/SDL.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>


constexpr int DIM_Y = 2160; 
constexpr int DIM_X = 3840; 
constexpr float GAMMA = 1.2f;
constexpr float INV_GAMMA = 1.0f / GAMMA;

#define SDL_FLAGS SDL_INIT_VIDEO

SDL_Window* window = nullptr;
SDL_Renderer* renderer = nullptr;

bool video_init_sdl(int width, int height) {
    if (SDL_Init(SDL_FLAGS) < 0) {
        fprintf(stderr, "Error initializing SDL3: %s\n", SDL_GetError());
        return false;
    }

    window = SDL_CreateWindow("Video Player",885 ,540 , SDL_WINDOW_RESIZABLE);
    if (!window) {
        fprintf(stderr, "Error creating window: %s\n", SDL_GetError());
        return false;
    }

    renderer = SDL_CreateRenderer(window, nullptr);
    if (!renderer) {
        fprintf(stderr, "Error creating renderer: %s\n", SDL_GetError());
        return false;
    }


    SDL_SetRenderVSync(renderer, 1);

    return true;
}

void quit() {
    if (renderer) SDL_DestroyRenderer(renderer);
    if (window) SDL_DestroyWindow(window);
    SDL_Quit();
}

void demosaick(const uint8_t* bayer, uint8_t* r_dem, uint8_t* g_dem, uint8_t* b_dem)
{
    #pragma omp parallel for
    for (int x = 0; x < DIM_Y; x += 2) {
        for (int y = 0; y < DIM_X; y += 2) {
            int idx_r = x * DIM_X + y;
            int idx_g1 = x * DIM_X + (y + 1);
            int idx_g2 = (x + 1) * DIM_X + y;
            int idx_b = (x + 1) * DIM_X + (y + 1);

            uint8_t r = bayer[idx_r];
            uint8_t g1 = bayer[idx_g1];
            uint8_t b = bayer[idx_b];
            uint8_t g2 = bayer[idx_g2];
 

            r_dem[idx_r] = r;
            r_dem[idx_g1] = r;
            r_dem[idx_g2] = r;
            r_dem[idx_b] = r;

            g_dem[idx_r] = g2;
            g_dem[idx_g1] = g1;
            g_dem[idx_g2] = g2;
            g_dem[idx_b] = g1;

            b_dem[idx_r] = b;
            b_dem[idx_g1] = b;
            b_dem[idx_g2] = b;
            b_dem[idx_b] = b;
        }
    }
}

void process_video_stream_sdl(const std::string& input_path)
{
    std::ifstream input_stream(input_path, std::ios::binary);
    if (!input_stream.is_open()) {
        std::cerr << "Error opening file!" << std::endl;
        return;
    }

    constexpr size_t G_SIZE = (DIM_Y / 2) * DIM_X;
    constexpr size_t B_SIZE = (DIM_Y / 2) * (DIM_X / 2);
    constexpr size_t R_SIZE = (DIM_Y / 2) * (DIM_X / 2);
    constexpr size_t FRAME_SIZE = G_SIZE + B_SIZE + R_SIZE;

    std::vector<uint8_t> frame(G_SIZE + R_SIZE + B_SIZE);
    std::vector<uint8_t> bayer_rev(DIM_Y * DIM_X);

    std::vector<uint8_t> r_dem(DIM_Y * DIM_X);
    std::vector<uint8_t> g_dem(DIM_Y * DIM_X);
    std::vector<uint8_t> b_dem(DIM_Y * DIM_X);

    std::vector<uint8_t> y_plane(DIM_Y * DIM_X);
    std::vector<uint8_t> u_plane(DIM_Y * (DIM_X / 2));
    std::vector<uint8_t> v_plane(DIM_Y * (DIM_X / 2));

    SDL_Texture* texture = SDL_CreateTexture(
        renderer,
        SDL_PIXELFORMAT_IYUV,
        SDL_TEXTUREACCESS_STREAMING,
        DIM_X,   
        DIM_Y    
    );

    bool quit_flag = false;
    SDL_Event e;
    int frame_count = 0;
    int total_time_ms = 0;

    constexpr int TARGET_FPS = 30;
    constexpr int FRAME_TIME_MS = 1000 / TARGET_FPS;

    while (!quit_flag) {
        auto frame_start = std::chrono::high_resolution_clock::now();

        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_EVENT_QUIT ||
                (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_ESCAPE)) {
                quit_flag = true;
            }
        }

        input_stream.read(reinterpret_cast<char*>(frame.data()), FRAME_SIZE);
        if (input_stream.gcount() != FRAME_SIZE) break;

        uint8_t* g = frame.data();
        uint8_t* b = g + G_SIZE;
        uint8_t* r = b + B_SIZE;

        // Bayer reconstruction
        for (int x = 0; x < DIM_Y; ++x) {
            for (int y = 0; y < DIM_X; ++y) {
                if ((x % 2 == 0) && (y % 2 == 0))
                    bayer_rev[x * DIM_X + y] = r[(x / 2) * (DIM_X / 2) + (y / 2)];
                else if ((x % 2 == 1) && (y % 2 == 1))
                    bayer_rev[x * DIM_X + y] = b[(x / 2) * (DIM_X / 2) + (y / 2)];
                else
                    bayer_rev[x * DIM_X + y] = g[(x / 2) * DIM_X + y];
            }
        }

        demosaick(bayer_rev.data(), r_dem.data(), g_dem.data(), b_dem.data());

        // White balance
        float r_sum = 0.0f, g_sum = 0.0f, b_sum = 0.0f;
        for (size_t i = 0; i < r_dem.size(); ++i) {
            r_sum += r_dem[i];
            g_sum += g_dem[i];
            b_sum += b_dem[i];
        }

        float r_mean = r_sum / r_dem.size();
        float g_mean = g_sum / g_dem.size();
        float b_mean = b_sum / b_dem.size();
        float r_scale = g_mean / r_mean;
        float b_scale = g_mean / b_mean;

        #pragma omp parallel for
        for (int x = 0; x < DIM_Y; ++x) {
            for (int y = 0; y < DIM_X; ++y) {
                int i = x * DIM_X + y;

                int R = std::clamp(int(r_dem[i] * r_scale), 0, 255);
                int G = g_dem[i];
                int B = std::clamp(int(b_dem[i] * b_scale), 0, 255);
                
                float Yf = 0.257f * R + 0.504f * G + 0.098f * B + 16.0f;
                float Uf = -0.148f * R - 0.291f * G + 0.439f * B + 128.0f;
                float Vf = 0.439f * R - 0.368f * G - 0.071f * B + 128.0f;

                int Y = std::clamp(static_cast<int>(std::round(Yf)), 0, 255);
                y_plane[i] = static_cast<uint8_t>(Y);

                if (x % 2 == 0 && y % 2 == 0) {
                    int U = std::clamp(static_cast<int>(std::round(Uf)), 0, 255);
                    int V = std::clamp(static_cast<int>(std::round(Vf)), 0, 255);

                    int uv_index = (x / 2) * (DIM_X / 2) + (y / 2);
                    u_plane[uv_index] = static_cast<uint8_t>(U);
                    v_plane[uv_index] = static_cast<uint8_t>(V);
                }
            }
        }

        SDL_UpdateYUVTexture(texture, nullptr,
            y_plane.data(), DIM_X,
            u_plane.data(), DIM_X / 2,
            v_plane.data(), DIM_X / 2);

        SDL_RenderClear(renderer);
        SDL_RenderTexture(renderer, texture, nullptr, nullptr);
        SDL_RenderPresent(renderer);

        frame_count++;
        auto after_processing = std::chrono::high_resolution_clock::now();
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(after_processing - frame_start).count();

        int delay_ms = FRAME_TIME_MS - static_cast<int>(elapsed_ms);
        if (delay_ms > 0) {
            SDL_Delay(delay_ms);
        }

        auto frame_end = std::chrono::high_resolution_clock::now();
        auto total_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(frame_end - frame_start).count();
        std::cout << "Frame " << frame_count << " time= " << total_elapsed << " ms\n";
        total_time_ms += total_elapsed;
    }

    SDL_DestroyTexture(texture);
    std::cout << "Displayed " << frame_count << " frames." << std::endl;
    std::cout << "Average time " << (total_time_ms / frame_count) << std::endl;
}


int main()
{
    //const std::string input_path = "../../../files/artificial_encoded_video.yuv";
    const std::string input_path = "../files/artificial_encoded_video.yuv";

    if (!video_init_sdl(DIM_X, DIM_Y)) {
        return EXIT_FAILURE;
    }

    process_video_stream_sdl(input_path);

    quit();
    return EXIT_SUCCESS;
}
