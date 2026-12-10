%% Soal 1: Dobot Magician Joint Servo & Quintic Trajectory Simulink Model
% Programmatically builds 'soal1_dobot_servo.slx', simulates closed-loop
% joint PID tracking for a quintic MoveJ trajectory, and compares against
% CoppeliaSim CSV telemetry if present.

clear; clc; close all;

modelName = 'soal1_dobot_servo';
if bdIsLoaded(modelName)
    close_system(modelName, 0);
end
if exist([modelName '.slx'], 'file')
    delete([modelName '.slx']);
end

%% 1. Parameters (Auto-loads CoppeliaSim Cycle-1 reference if available)
csvPath = fullfile('..', 'logs', 'soal1_trace.csv');
has_csv = exist(csvPath, 'file') == 2;
if has_csv
    T_csv = readtable(csvPath);
    if ismember('q1_ref', T_csv.Properties.VariableNames)
        t_vec = T_csv.time_s - T_csv.time_s(1);
        q_ref = [T_csv.q1_ref, T_csv.q2_ref, T_csv.q3_ref];
    else
        has_csv = false;
    end
end

if ~has_csv
    T_traj = 2.0;
    dt     = 0.01;
    t_vec  = (0:dt:T_traj+0.5)';
    q0 = [0.0, 0.25, 0.45];
    qf = [0.85, 0.55, 0.75];
    tau = min(max(t_vec / T_traj, 0), 1);
    s   = 10*tau.^3 - 15*tau.^4 + 6*tau.^5;
    q_ref = q0 + s .* (qf - q0);
end

% Reference timeseries for Simulink From Workspace block
q_ref_ts = timeseries(q_ref, t_vec); %#ok<NASGU>

% Dobot joint servo plant G(s) = Km / (s * (tau_m*s + 1)) with velocity cap
% matching CoppeliaSim Dobot motor limit (~0.45 rad/s)
Km    = 1.0;
tau_m = 0.05;
Kp    = 6.0;
Ki    = 0.2;
Kd    = 0.15;
v_sat = 0.45;

%% 2. Programmatically Build Simulink Model
new_system(modelName);
open_system(modelName);
set_param(modelName, 'StopTime', num2str(t_vec(end)), 'Solver', 'ode45', 'MaxStep', '0.01');

add_block('simulink/Sources/From Workspace', [modelName '/q_ref'], ...
    'VariableName', 'q_ref_ts', 'Position', [30 140 110 170]);
add_block('simulink/Signal Routing/Demux', [modelName '/Demux'], ...
    'Outputs', '3', 'Position', [150 90 155 220]);
add_block('simulink/Signal Routing/Mux', [modelName '/Mux'], ...
    'Inputs', '3', 'Position', [620 90 625 220]);
add_block('simulink/Sinks/To Workspace', [modelName '/q_out'], ...
    'VariableName', 'q_sim_out', 'SaveFormat', 'Timeseries', ...
    'Position', [680 140 760 170]);
add_block('simulink/Sinks/Scope', [modelName '/Scope'], ...
    'Position', [680 210 720 240]);

add_line(modelName, 'q_ref/1', 'Demux/1');

for j = 1:3
    y0 = 60 + (j - 1) * 90;
    sName = sprintf('Sum_%d', j);
    pName = sprintf('PID_%d', j);
    vName = sprintf('VelSat_%d', j);
    gName = sprintf('JointPlant_%d', j);

    add_block('simulink/Math Operations/Sum', [modelName '/' sName], ...
        'Inputs', '|+-', 'Position', [210 y0 230 y0+20]);
    add_block('simulink/Continuous/PID Controller', [modelName '/' pName], ...
        'P', num2str(Kp), 'I', num2str(Ki), 'D', num2str(Kd), ...
        'Position', [280 y0-10 340 y0+30]);
    add_block('simulink/Discontinuities/Saturation', [modelName '/' vName], ...
        'UpperLimit', num2str(v_sat), 'LowerLimit', num2str(-v_sat), 'Position', [390 y0-5 430 y0+25]);
    add_block('simulink/Continuous/Transfer Fcn', [modelName '/' gName], ...
        'Numerator', ['[' num2str(Km) ']'], ...
        'Denominator', ['[' num2str(tau_m) ' 1 0]'], ...
        'Position', [480 y0-10 560 y0+30]);

    add_line(modelName, sprintf('Demux/%d', j), [sName '/1']);
    add_line(modelName, [sName '/1'], [pName '/1']);
    add_line(modelName, [pName '/1'], [vName '/1']);
    add_line(modelName, [vName '/1'], [gName '/1']);
    add_line(modelName, [gName '/1'], sprintf('Mux/%d', j));
    add_line(modelName, [gName '/1'], [sName '/2'], 'autorouting', 'on');
end

add_line(modelName, 'Mux/1', 'q_out/1');
add_line(modelName, 'Mux/1', 'Scope/1');

save_system(modelName);
simOut = sim(modelName);

%% 3. Plot Simulink Response and Optional CoppeliaSim Comparison
q_sl = simOut.q_sim_out;
figure('Name', 'Soal 1: Simulink vs CoppeliaSim Joint Tracking', 'Color', 'w');
for j = 1:3
    subplot(3, 1, j);
    plot(t_vec, rad2deg(q_ref(:, j)), 'k--', 'LineWidth', 1.2); hold on;
    plot(q_sl.Time, rad2deg(q_sl.Data(:, j)), 'b-', 'LineWidth', 1.5);
    grid on;
    ylabel(sprintf('J%d (deg)', j));
    if j == 1
        title('Soal 1: Dobot Joint Servo Response (Quintic Reference vs Simulink)');
        legend('Reference (Quintic)', 'Simulink Servo', 'Location', 'best');
    end
end
xlabel('Time (s)');

% Overlay CoppeliaSim trace CSV if exported by Python controller
csvPath = fullfile('..', 'logs', 'soal1_trace.csv');
if exist(csvPath, 'file')
    T = readtable(csvPath);
    t_cs = T.time_s - T.time_s(1);
    for j = 1:3
        subplot(3, 1, j);
        col = sprintf('q%d_rad', j);
        if ismember(col, T.Properties.VariableNames)
            plot(t_cs, rad2deg(T.(col)), 'r:', 'LineWidth', 1.8);
            q_interp = interp1(q_sl.Time, q_sl.Data(:, j), t_cs, 'linear', 'extrap');
            rmse_deg = rad2deg(sqrt(mean((q_interp - T.(col)).^2)));
            fprintf('Joint %d RMSE (Simulink vs CoppeliaSim): %.3f deg\n', j, rmse_deg);
        end
    end
    subplot(3, 1, 1);
    legend('Reference (Quintic)', 'Simulink Servo', 'CoppeliaSim', 'Location', 'best');
else
    fprintf('Simulink model saved as %s.slx. Run Python Soal 1 to generate %s for overlay.\n', modelName, csvPath);
end
