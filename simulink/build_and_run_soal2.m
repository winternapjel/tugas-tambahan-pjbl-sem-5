%% Soal 2: Pioneer P3DX Unicycle Kinematics & 3-Target APF Simulink Model
% Programmatically builds 'soal2_p3dx_unicycle.slx', simulates unicycle
% pose control across all 3 targets (T1 -> T2 -> T3) avoiding both plants,
% and overlays the CoppeliaSim P3DX XY path from logs/soal2_trace.csv.

clear; clc; close all;
clear soal2_unicycle_rhs;

modelName = 'soal2_p3dx_unicycle';
if bdIsLoaded(modelName)
    close_system(modelName, 0);
end
if exist([modelName '.slx'], 'file')
    delete([modelName '.slx']);
end

%% 1. Parameters (Matched to soal2_obstacle_avoidance.ttt)
x0 = -1.6; y0 = -1.2; th0 = 0.0;
targets   = [-1.00,  1.20;
              0.75, -1.00;
              1.50,  1.20];
obstacles = [-0.20,  0.40, 0.25;
              0.80, -0.20, 0.25];

kv     = 1.0;
kw     = 2.6;
v_max  = 0.65;
w_max  = 1.8;
k_att  = 1.4;
k_rep  = 0.14;
d0     = 0.70;

%% 2. Programmatically Build Simulink Model
new_system(modelName);
open_system(modelName);
set_param(modelName, 'StopTime', '40', 'Solver', 'ode45', 'MaxStep', '0.02');

% State integrators [x; y; theta]
add_block('simulink/Continuous/Integrator', [modelName '/PoseInt'], ...
    'InitialCondition', sprintf('[%g; %g; %g]', x0, y0, th0), ...
    'Position', [480 120 520 160]);

% Built-in MATLABFcn block (compatible across all MATLAB/Simulink versions)
add_block('built-in/MATLABFcn', [modelName '/UnicycleAPF'], ...
    'MATLABFcn', sprintf('soal2_unicycle_rhs(u, %g, %g, %g, %g, %g, %g, %g)', ...
        kv, kw, v_max, w_max, k_att, k_rep, d0), ...
    'OutputDimensions', '3', ...
    'Position', [210 115 390 165]);

add_block('simulink/Sinks/To Workspace', [modelName '/PoseOut'], ...
    'VariableName', 'pose_sl_out', 'SaveFormat', 'Timeseries', ...
    'Position', [600 125 680 155]);

add_line(modelName, 'UnicycleAPF/1', 'PoseInt/1');
add_line(modelName, 'PoseInt/1', 'PoseOut/1');
add_line(modelName, 'PoseInt/1', 'UnicycleAPF/1', 'autorouting', 'on');

save_system(modelName);
simOut = sim(modelName);

%% 3. Plot 3-Target XY Trajectory & CoppeliaSim Overlay
p = simOut.pose_sl_out.Data;
figure('Name', 'Soal 2: Simulink vs CoppeliaSim 3-Target Trajectory', 'Color', 'w');
plot(p(:, 1), p(:, 2), 'b-', 'LineWidth', 1.8); hold on;
plot(x0, y0, 'go', 'MarkerSize', 9, 'MarkerFaceColor', 'g');
plot(targets(:, 1), targets(:, 2), 'rx', 'MarkerSize', 11, 'LineWidth', 2.2);

for k = 1:size(targets, 1)
    text(targets(k, 1) + 0.06, targets(k, 2) + 0.06, sprintf('T%d', k), ...
        'FontWeight', 'bold', 'Color', [0.8 0 0]);
end
for k = 1:size(obstacles, 1)
    viscircles([obstacles(k, 1), obstacles(k, 2)], obstacles(k, 3), 'Color', [0.35 0.35 0.35]);
end

% Plot U-trap outline for arena context
plot([-0.5, 0.2, 0.2, -0.5], [-0.55, -0.55, -1.45, -1.45], 'k-', 'LineWidth', 2.5);

axis equal; grid on;
xlim([-2.0, 2.0]); ylim([-2.0, 2.0]);
xlabel('X (m)'); ylabel('Y (m)');
title('Soal 2: 3-Target Unicycle Trajectory (Simulink vs CoppeliaSim)');

csvPath = fullfile('..', 'logs', 'soal2_trace.csv');
if exist(csvPath, 'file')
    T = readtable(csvPath);
    plot(T.x_m, T.y_m, 'r--', 'LineWidth', 1.6);
    legend('Simulink Unicycle (3 Targets)', 'Start', 'Targets (T1-T3)', 'U-Trap', 'CoppeliaSim P3DX', 'Location', 'best');
else
    legend('Simulink Unicycle (3 Targets)', 'Start', 'Targets (T1-T3)', 'U-Trap', 'Location', 'best');
end
