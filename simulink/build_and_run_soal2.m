%% Soal 2: Pioneer P3DX Unicycle Kinematics & Go-to-Goal / APF Simulink Model
% Programmatically builds 'soal2_p3dx_unicycle.slx', simulates unicycle
% pose control with APF obstacle avoidance, and overlays CoppeliaSim XY path.

clear; clc; close all;

modelName = 'soal2_p3dx_unicycle';
if bdIsLoaded(modelName)
    close_system(modelName, 0);
end
if exist([modelName '.slx'], 'file')
    delete([modelName '.slx']);
end

%% 1. Parameters (Matched to soal2_obstacle_avoidance.ttt)
x0 = -1.6; y0 = -1.2; th0 = 0.0;
xg = -1.0; yg = 1.2;
% Static obstacle center (m) for Simulink APF test
obs_x = -0.2; obs_y = 0.4;

kv     = 0.8;
kw     = 2.2;
v_max  = 0.65;
w_max  = 1.8;
k_att  = 1.4;
k_rep  = 0.14;
d0     = 0.65;

%% 2. Programmatically Build Simulink Model
new_system(modelName);
open_system(modelName);
set_param(modelName, 'StopTime', '35', 'Solver', 'ode45', 'MaxStep', '0.02');

% State integrators [x; y; theta]
add_block('simulink/Continuous/Integrator', [modelName '/PoseInt'], ...
    'InitialCondition', sprintf('[%g; %g; %g]', x0, y0, th0), ...
    'Position', [480 120 520 160]);

% Built-in MATLABFcn block (compatible across all MATLAB/Simulink versions)
add_block('built-in/MATLABFcn', [modelName '/UnicycleAPF'], ...
    'MATLABFcn', sprintf('soal2_unicycle_rhs(u, %g, %g, %g, %g, %g, %g, %g, %g, %g, %g, %g)', ...
        xg, yg, obs_x, obs_y, kv, kw, v_max, w_max, k_att, k_rep, d0), ...
    'OutputDimensions', '3', ...
    'Position', [220 115 390 165]);

add_block('simulink/Sinks/To Workspace', [modelName '/PoseOut'], ...
    'VariableName', 'pose_sl_out', 'SaveFormat', 'Timeseries', ...
    'Position', [600 125 680 155]);

add_line(modelName, 'UnicycleAPF/1', 'PoseInt/1');
add_line(modelName, 'PoseInt/1', 'PoseOut/1');
add_line(modelName, 'PoseInt/1', 'UnicycleAPF/1', 'autorouting', 'on');

save_system(modelName);
simOut = sim(modelName);

%% 3. Plot XY Trajectory & Optional CoppeliaSim Overlay
p = simOut.pose_sl_out.Data;
figure('Name', 'Soal 2: Simulink vs CoppeliaSim Trajectory', 'Color', 'w');
plot(p(:, 1), p(:, 2), 'b-', 'LineWidth', 1.8); hold on;
plot(x0, y0, 'go', 'MarkerSize', 9, 'MarkerFaceColor', 'g');
plot(xg, yg, 'rx', 'MarkerSize', 11, 'LineWidth', 2);
viscircles([obs_x, obs_y], 0.25, 'Color', [0.3 0.3 0.3]);
axis equal; grid on;
xlabel('X (m)'); ylabel('Y (m)');
title('Soal 2: Unicycle APF Trajectory (Simulink vs CoppeliaSim)');

csvPath = fullfile('..', 'logs', 'soal2_trace.csv');
if exist(csvPath, 'file')
    T = readtable(csvPath);
    plot(T.x_m, T.y_m, 'r--', 'LineWidth', 1.5);
    legend('Simulink Unicycle', 'Start', 'Goal', 'CoppeliaSim P3DX', 'Location', 'best');
else
    legend('Simulink Unicycle', 'Start', 'Goal', 'Location', 'best');
    fprintf('Simulink model saved as %s.slx. Run Python Soal 2 to generate %s for overlay.\n', modelName, csvPath);
end
