#include <iostream>
#include <cmath>
#include <cassert>
#include <cuda_runtime.h>
#include "rocketsim_cuda/math/vec3.cuh"
#include "rocketsim_cuda/physics/arena_sdf.cuh"

using namespace rocketsim_cuda;

struct SdfTestResult {
    float dist_floor;
    Vec3 normal_floor;

    float dist_wall_x;
    Vec3 normal_wall_x;

    float dist_wall_y;
    Vec3 normal_wall_y;

    float dist_ceil;
    Vec3 normal_ceil;

    float dist_chamfer;
    Vec3 normal_chamfer;

    float dist_goal;
    Vec3 normal_goal;

    float dist_goal_mouth;
    Vec3 normal_goal_mouth;

    float dist_goalpost;
    Vec3 normal_goalpost;

    float dist_crossbar;
    Vec3 normal_crossbar;

    bool ray_hit_floor;
    float ray_dist_floor;
    Vec3 ray_normal_floor;

    bool ray_hit_ramp;
    float ray_dist_ramp;
    Vec3 ray_normal_ramp;

    bool pred_orange_ok;
    int32_t pred_orange_team;
    bool pred_blue_ok;
    int32_t pred_blue_team;
    bool pred_slow_ok;
    bool pred_wide_ok;
    bool score_inside_ok;
    bool score_past_ok;
};

__global__ void TestSdfKernel(SdfTestResult* result) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    // 1. Floor center test (0, 0, 100)
    arena_sdf_and_normal(Vec3(0.0f, 0.0f, 100.0f), result->dist_floor, result->normal_floor);

    // 2. Side wall test (4000, 0, 1000)
    arena_sdf_and_normal(Vec3(4000.0f, 0.0f, 1000.0f), result->dist_wall_x, result->normal_wall_x);

    // 3. Back wall test (0, 5000, 1000)
    arena_sdf_and_normal(Vec3(0.0f, 5000.0f, 1000.0f), result->dist_wall_y, result->normal_wall_y);

    // 4. Ceiling test (0, 0, 2000)
    arena_sdf_and_normal(Vec3(0.0f, 0.0f, 2000.0f), result->dist_ceil, result->normal_ceil);

    // 5. Chamfer 45-degree line test: at (3520, 4544, 1000), x + y = 8064
    // Test point 10 UU inside: (3520 - 5*sqrt(2), 4544 - 5*sqrt(2), 1000)
    arena_sdf_and_normal(Vec3(3520.0f, 4544.0f, 1000.0f), result->dist_chamfer, result->normal_chamfer);

    // 6. Goal cavity test (0, 5500, 300)
    arena_sdf_and_normal(Vec3(0.0f, 5500.0f, 300.0f), result->dist_goal, result->normal_goal);

    // 6b. Goal mouth approach test (0, 5050, 200) -> open mouth, floor is closest (dist = 200, nz = +1)
    arena_sdf_and_normal(Vec3(0.0f, 5050.0f, 200.0f), result->dist_goal_mouth, result->normal_goal_mouth);

    // 6c. Goalpost rim approach test (850, 5070, 200) -> closest to (892.8, 5120)
    arena_sdf_and_normal(Vec3(850.0f, 5070.0f, 200.0f), result->dist_goalpost, result->normal_goalpost);

    // 6d. Crossbar rim approach test (0, 5070, 600) -> closest to (y=5120, z=642.7)
    arena_sdf_and_normal(Vec3(0.0f, 5070.0f, 600.0f), result->dist_crossbar, result->normal_crossbar);

    // 7. Raycast straight down to flat floor
    result->ray_hit_floor = raycast_arena_sdf(
        Vec3(0.0f, 0.0f, 36.0f),
        Vec3(0.0f, 0.0f, -1.0f),
        50.0f,
        &result->ray_dist_floor,
        &result->ray_normal_floor
    );

    // 8. Raycast down onto corner ramp
    result->ray_hit_ramp = raycast_arena_sdf(
        Vec3(4000.0f, 0.0f, 100.0f),
        Vec3(0.0f, 0.0f, -1.0f),
        150.0f,
        &result->ray_dist_ramp,
        &result->ray_normal_ramp
    );

    // 9. Goal extrapolation tests (is_ball_probably_going_in)
    int32_t team_o = -1;
    result->pred_orange_ok = is_ball_probably_going_in(
        Vec3(0.0f, 0.0f, 100.0f), Vec3(0.0f, 3000.0f, 0.0f), 2.0f, 0.0f, &team_o
    );
    result->pred_orange_team = team_o;

    int32_t team_b = -1;
    result->pred_blue_ok = is_ball_probably_going_in(
        Vec3(0.0f, 0.0f, 100.0f), Vec3(0.0f, -3000.0f, 0.0f), 2.0f, 0.0f, &team_b
    );
    result->pred_blue_team = team_b;

    int32_t dummy = -1;
    result->pred_slow_ok = is_ball_probably_going_in(
        Vec3(0.0f, 0.0f, 100.0f), Vec3(0.0f, 500.0f, 0.0f), 2.0f, 0.0f, &dummy
    );
    result->pred_wide_ok = is_ball_probably_going_in(
        Vec3(0.0f, 0.0f, 100.0f), Vec3(2000.0f, 3000.0f, 0.0f), 2.0f, 0.0f, &dummy
    );

    // 10. Goal scored boundary tests (is_ball_scored)
    result->score_inside_ok = is_ball_scored(Vec3(0.0f, 5000.0f, 100.0f));
    result->score_past_ok = is_ball_scored(Vec3(0.0f, 5300.0f, 100.0f));
}

int main() {
    std::cout << "[TestSdf] Running CUDA analytical SDF and raycast unit tests...\n";

    SdfTestResult* d_res = nullptr;
    cudaMalloc(&d_res, sizeof(SdfTestResult));

    TestSdfKernel<<<1, 1>>>(d_res);
    cudaDeviceSynchronize();

    SdfTestResult h_res;
    cudaMemcpy(&h_res, d_res, sizeof(SdfTestResult), cudaMemcpyDeviceToHost);
    cudaFree(d_res);

    // 1. Verify Floor Center
    std::cout << "  Floor (0, 0, 100): dist = " << h_res.dist_floor 
              << ", normal = (" << h_res.normal_floor.x << ", " << h_res.normal_floor.y << ", " << h_res.normal_floor.z << ")\n";
    assert(std::fabs(h_res.dist_floor - 100.0f) < 1e-3f);
    assert(std::fabs(h_res.normal_floor.z - 1.0f) < 1e-4f);

    // 2. Verify Side Wall (4000, 0, 1000) -> extent 4096 => dist 96, nx = -1
    std::cout << "  Side Wall (4000, 0, 1000): dist = " << h_res.dist_wall_x 
              << ", normal = (" << h_res.normal_wall_x.x << ", " << h_res.normal_wall_x.y << ", " << h_res.normal_wall_x.z << ")\n";
    assert(std::fabs(h_res.dist_wall_x - 96.0f) < 1e-3f);
    assert(std::fabs(h_res.normal_wall_x.x - (-1.0f)) < 1e-4f);

    // 3. Verify Back Wall (0, 5000, 1000) -> extent 5120 => dist 120, ny = -1
    std::cout << "  Back Wall (0, 5000, 1000): dist = " << h_res.dist_wall_y 
              << ", normal = (" << h_res.normal_wall_y.x << ", " << h_res.normal_wall_y.y << ", " << h_res.normal_wall_y.z << ")\n";
    assert(std::fabs(h_res.dist_wall_y - 120.0f) < 1e-3f);
    assert(std::fabs(h_res.normal_wall_y.y - (-1.0f)) < 1e-4f);

    // 4. Verify Ceiling (0, 0, 2000) -> height 2048 => dist 48, nz = -1
    std::cout << "  Ceiling (0, 0, 2000): dist = " << h_res.dist_ceil 
              << ", normal = (" << h_res.normal_ceil.x << ", " << h_res.normal_ceil.y << ", " << h_res.normal_ceil.z << ")\n";
    assert(std::fabs(h_res.dist_ceil - 48.0f) < 1e-3f);
    assert(std::fabs(h_res.normal_ceil.z - (-1.0f)) < 1e-4f);

    // 5. Verify Chamfer (3520, 4544, 1000) -> x + y = 8064 => dist = 0, nx = -sqrt(0.5), ny = -sqrt(0.5)
    std::cout << "  Chamfer (3520, 4544, 1000): dist = " << h_res.dist_chamfer 
              << ", normal = (" << h_res.normal_chamfer.x << ", " << h_res.normal_chamfer.y << ", " << h_res.normal_chamfer.z << ")\n";
    assert(std::fabs(h_res.dist_chamfer) < 1e-3f);
    assert(std::fabs(h_res.normal_chamfer.x - (-0.70710678f)) < 1e-3f);
    assert(std::fabs(h_res.normal_chamfer.y - (-0.70710678f)) < 1e-3f);

    // 6. Verify Goal Interior
    std::cout << "  Goal (0, 5500, 300): dist = " << h_res.dist_goal 
              << ", normal = (" << h_res.normal_goal.x << ", " << h_res.normal_goal.y << ", " << h_res.normal_goal.z << ")\n";
    assert(h_res.dist_goal > 0.0f);

    // 6b. Verify Goal Mouth Approach (no invisible back wall)
    std::cout << "  Goal Mouth (0, 5050, 200): dist = " << h_res.dist_goal_mouth
              << ", normal = (" << h_res.normal_goal_mouth.x << ", " << h_res.normal_goal_mouth.y << ", " << h_res.normal_goal_mouth.z << ")\n";
    assert(std::fabs(h_res.dist_goal_mouth - 200.0f) < 1e-3f);
    assert(std::fabs(h_res.normal_goal_mouth.z - 1.0f) < 1e-4f);

    // 6c. Verify Goalpost Rim Approach
    const float expected_post_dist = std::sqrt((892.8f - 850.0f) * (892.8f - 850.0f) + 50.0f * 50.0f);
    std::cout << "  Goalpost Rim (850, 5070, 200): dist = " << h_res.dist_goalpost
              << ", normal = (" << h_res.normal_goalpost.x << ", " << h_res.normal_goalpost.y << ", " << h_res.normal_goalpost.z << ")\n";
    assert(std::fabs(h_res.dist_goalpost - expected_post_dist) < 1e-3f);
    assert(h_res.normal_goalpost.x < -0.5f && h_res.normal_goalpost.y < -0.5f);
    assert(std::fabs(h_res.normal_goalpost.z) < 1e-4f);

    // 6d. Verify Crossbar Rim Approach
    const float expected_bar_dist = std::sqrt(50.0f * 50.0f + (642.7f - 600.0f) * (642.7f - 600.0f));
    std::cout << "  Crossbar Rim (0, 5070, 600): dist = " << h_res.dist_crossbar
              << ", normal = (" << h_res.normal_crossbar.x << ", " << h_res.normal_crossbar.y << ", " << h_res.normal_crossbar.z << ")\n";
    assert(std::fabs(h_res.dist_crossbar - expected_bar_dist) < 1e-3f);
    assert(std::fabs(h_res.normal_crossbar.x) < 1e-4f);
    assert(h_res.normal_crossbar.y < -0.5f && h_res.normal_crossbar.z < -0.5f);

    // 7. Verify Raycast to Floor
    std::cout << "  Raycast Floor: hit = " << h_res.ray_hit_floor << ", dist = " << h_res.ray_dist_floor << "\n";
    assert(h_res.ray_hit_floor);
    assert(std::fabs(h_res.ray_dist_floor - 36.0f) < 1e-3f);
    assert(std::fabs(h_res.ray_normal_floor.z - 1.0f) < 1e-4f);

    // 8. Verify Raycast to Ramp
    std::cout << "  Raycast Ramp: hit = " << h_res.ray_hit_ramp << ", dist = " << h_res.ray_dist_ramp 
              << ", normal = (" << h_res.ray_normal_ramp.x << ", " << h_res.ray_normal_ramp.y << ", " << h_res.ray_normal_ramp.z << ")\n";
    assert(h_res.ray_hit_ramp);
    assert(h_res.ray_dist_ramp > 0.0f && h_res.ray_dist_ramp <= 100.0f);

    // 9. Verify Goal Extrapolation
    std::cout << "  Goal Extrapolation (Orange): hit = " << h_res.pred_orange_ok << ", team = " << h_res.pred_orange_team << "\n";
    assert(h_res.pred_orange_ok);
    assert(h_res.pred_orange_team == 1);

    std::cout << "  Goal Extrapolation (Blue): hit = " << h_res.pred_blue_ok << ", team = " << h_res.pred_blue_team << "\n";
    assert(h_res.pred_blue_ok);
    assert(h_res.pred_blue_team == 0);

    assert(!h_res.pred_slow_ok);
    assert(!h_res.pred_wide_ok);

    // 10. Verify Goal Scored Threshold
    assert(!h_res.score_inside_ok);
    assert(h_res.score_past_ok);

    std::cout << "[+] All Analytical SDF & Raycast tests passed successfully!\n";
    return 0;
}
