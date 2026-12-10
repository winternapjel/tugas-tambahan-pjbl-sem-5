%% Soal 3: Sorting Robot Conveyor & Discrete-Event Throughput Model (Simulink)
% Models conveyor transport timing + sorting cycle saturation for Mode A
% (stop-and-pick) vs Mode B (moving conveyor) across belt speeds, and
% compares theoretical/Simulink throughput with CoppeliaSim 5-minute runs.

clear; clc; close all;

modelName = 'soal3_sorting_timing';
if bdIsLoaded(modelName)
    close_system(modelName, 0);
end
if exist([modelName '.slx'], 'file')
    delete([modelName '.slx']);
end

%% 1. Parameters (Match your CoppeliaSim scene spacing & Dobot cycle time)
dx_spacing = 0.25;     % Distance between spawned blocks on conveyor (m)
T_cycle    = 3.2;      % Measured Dobot pick-place-return cycle time (s)
v_speeds   = linspace(0.02, 0.14, 25); % Conveyor speed sweep (m/s)

% Mode A (Stop-and-Pick): conveyor stops for T_cycle on every block
thr_modeA = 60.0 ./ ((dx_spacing ./ v_speeds) + T_cycle);

% Mode B (Moving Conveyor): no belt stop, saturates at 60/T_cycle
lambda_in = 60.0 .* v_speeds ./ dx_spacing;
thr_modeB = min(lambda_in, 60.0 / T_cycle);
miss_rate_B = max(0, (lambda_in - thr_modeB) ./ lambda_in) * 100;

%% 2. Build Simple Simulink Transport Delay + Rate Limiter Model
new_system(modelName);
open_system(modelName);
set_param(modelName, 'StopTime', '300', 'Solver', 'FixedStepDiscrete', 'FixedStep', '0.1');

add_block('simulink/Sources/Constant', [modelName '/BeltSpeed'], ...
    'Value', '0.07', 'Position', [40 90 90 120]);
add_block('simulink/Math Operations/Gain', [modelName '/ArrivalRate'], ...
    'Gain', sprintf('60/%g', dx_spacing), 'Position', [150 90 230 120]);
add_block('simulink/Discontinuities/Saturation', [modelName '/RobotCapacity'], ...
    'UpperLimit', sprintf('60/%g', T_cycle), 'LowerLimit', '0', ...
    'Position', [290 90 360 120]);
add_block('simulink/Continuous/Transport Delay', [modelName '/BeltDelay'], ...
    'DelayTime', num2str(dx_spacing / 0.07), 'Position', [420 90 480 120]);
add_block('simulink/Sinks/To Workspace', [modelName '/ThroughputOut'], ...
    'VariableName', 'thr_sim_out', 'SaveFormat', 'Timeseries', ...
    'Position', [540 90 630 120]);

add_line(modelName, 'BeltSpeed/1', 'ArrivalRate/1');
add_line(modelName, 'ArrivalRate/1', 'RobotCapacity/1');
add_line(modelName, 'RobotCapacity/1', 'BeltDelay/1');
add_line(modelName, 'BeltDelay/1', 'ThroughputOut/1');

save_system(modelName);
sim(modelName);

%% 3. Plot Throughput & Missed Rate Sweep (+ CoppeliaSim Overlay if present)
figure('Name', 'Soal 3: Sorting Throughput vs Conveyor Speed', 'Color', 'w');
subplot(2, 1, 1);
plot(v_speeds, thr_modeA, 'b--', 'LineWidth', 1.6); hold on;
plot(v_speeds, thr_modeB, 'k-', 'LineWidth', 1.8);
grid on;
ylabel('Throughput (blocks/min)');
title('Soal 3: Theoretical/Simulink Sorting Throughput vs Conveyor Speed');
legend('Mode A (Stop-and-Pick)', 'Mode B (Moving Conveyor)', 'Location', 'northwest');

subplot(2, 1, 2);
plot(v_speeds, miss_rate_B, 'r-', 'LineWidth', 1.6); hold on;
yline(5.0, 'k:', 'Max Allowed Missed (5%)', 'LineWidth', 1.2);
grid on;
xlabel('Conveyor Speed v_{belt} (m/s)');
ylabel('Missed Blocks (%)');
title('Predicted Missed Block Rate (Mode B Saturation)');

csvPath = fullfile('..', 'logs', 'soal3_summary.csv');
if exist(csvPath, 'file')
    T = readtable(csvPath);
    subplot(2, 1, 1);
    scatter(T.belt_speed_mps, T.throughput_bpm, 55, 'ro', 'filled');
    legend('Mode A (Model)', 'Mode B (Model)', 'CoppeliaSim 5-min Runs', 'Location', 'northwest');
else
    fprintf('Simulink model saved as %s.slx. Run Python Soal 3 to generate %s for overlay.\n', modelName, csvPath);
end
