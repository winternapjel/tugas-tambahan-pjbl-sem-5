%% Soal 4: KUKA youBot Mecanum Kinematics & 4-Wheel PID Simulink Model
% Programmatically builds 'soal4_youbot_mecanum.slx', tests pure forward,
% pure strafe, and pure rotation commands, and overlays CoppeliaSim logs.

clear; clc; close all;

modelName = 'soal4_youbot_mecanum';
if bdIsLoaded(modelName)
    close_system(modelName, 0);
end
if exist([modelName '.slx'], 'file')
    delete([modelName '.slx']);
end

%% 1. Mecanum Parameters (Update from CoppeliaSim scene introspection)
r  = 0.05;     % Wheel radius (m)
lx = 0.2355;   % Half wheelbase (m)
ly = 0.15;     % Half track width (m)
L  = lx + ly;

% 4x3 Inverse Kinematics Matrix J_inv: [vx; vy; wz] -> [wFL; wFR; wRL; wRR]
J_inv = (1/r) * [1, -1, -L;
                 1,  1,  L;
                 1,  1, -L;
                 1, -1,  L];

% 3x4 Forward Kinematics Pseudoinverse J_fwd
J_fwd = pinv(J_inv);

% Piecewise test command: 0-3s Forward, 3-6s Strafe, 6-9s Rotate
t_cmd = (0:0.02:9.0)';
xi_cmd = zeros(length(t_cmd), 3);
xi_cmd(t_cmd < 3.0, 1) = 0.30;                  % Pure forward vx = 0.30 m/s
xi_cmd(t_cmd >= 3.0 & t_cmd < 6.0, 2) = 0.25;   % Pure strafe  vy = 0.25 m/s
xi_cmd(t_cmd >= 6.0, 3) = 0.60;                 % Pure rotate  wz = 0.60 rad/s
xi_cmd_ts = timeseries(xi_cmd, t_cmd); %#ok<NASGU>

% Wheel motor plant G(s) = Kw / (tau_w*s + 1)
Kw    = 1.0;
tau_w = 0.06;
Kp    = 6.0;
Ki    = 25.0;

%% 2. Programmatically Build Simulink Model
new_system(modelName);
open_system(modelName);
set_param(modelName, 'StopTime', '9.0', 'Solver', 'ode45', 'MaxStep', '0.02');

add_block('simulink/Sources/From Workspace', [modelName '/TwistCmd'], ...
    'VariableName', 'xi_cmd_ts', 'Position', [20 180 100 210]);
add_block('simulink/Math Operations/Gain', [modelName '/MecanumIK'], ...
    'Gain', mat2str(J_inv), 'Multiplication', 'Matrix(K*u)', 'Position', [130 175 200 215]);
add_block('simulink/Signal Routing/Demux', [modelName '/DemuxW'], ...
    'Outputs', '4', 'Position', [230 90 235 300]);
add_block('simulink/Signal Routing/Mux', [modelName '/MuxW'], ...
    'Inputs', '4', 'Position', [610 90 615 300]);
add_block('simulink/Math Operations/Gain', [modelName '/MecanumFK'], ...
    'Gain', mat2str(J_fwd), 'Multiplication', 'Matrix(K*u)', 'Position', [650 175 720 215]);
add_block('simulink/Sinks/To Workspace', [modelName '/TwistOut'], ...
    'VariableName', 'xi_sl_out', 'SaveFormat', 'Timeseries', ...
    'Position', [760 180 840 210]);

add_line(modelName, 'TwistCmd/1', 'MecanumIK/1');
add_line(modelName, 'MecanumIK/1', 'DemuxW/1');

for w = 1:4
    y0 = 70 + (w - 1) * 75;
    sName = sprintf('WheelSum_%d', w);
    pName = sprintf('WheelPI_%d', w);
    gName = sprintf('WheelPlant_%d', w);

    add_block('simulink/Math Operations/Sum', [modelName '/' sName], ...
        'Inputs', '|+-', 'Position', [280 y0 300 y0+20]);
    add_block('simulink/Continuous/PID Controller', [modelName '/' pName], ...
        'Controller', 'PI', 'P', num2str(Kp), 'I', num2str(Ki), ...
        'Position', [350 y0-10 410 y0+30]);
    add_block('simulink/Continuous/Transfer Fcn', [modelName '/' gName], ...
        'Numerator', ['[' num2str(Kw) ']'], ...
        'Denominator', ['[' num2str(tau_w) ' 1]'], ...
        'Position', [460 y0-10 540 y0+30]);

    add_line(modelName, sprintf('DemuxW/%d', w), [sName '/1']);
    add_line(modelName, [sName '/1'], [pName '/1']);
    add_line(modelName, [pName '/1'], [gName '/1']);
    add_line(modelName, [gName '/1'], sprintf('MuxW/%d', w));
    add_line(modelName, [gName '/1'], [sName '/2'], 'autorouting', 'on');
end

add_line(modelName, 'MuxW/1', 'MecanumFK/1');
add_line(modelName, 'MecanumFK/1', 'TwistOut/1');

save_system(modelName);
simOut = sim(modelName);

%% 3. Plot Simulink Holonomic Velocity Tracking & CoppeliaSim Overlay
xi_sl = simOut.xi_sl_out;
labels = {'v_x (m/s)', 'v_y (m/s)', '\omega_z (rad/s)'};
figure('Name', 'Soal 4: Mecanum Holonomic Velocity Response', 'Color', 'w');
for k = 1:3
    subplot(3, 1, k);
    plot(t_cmd, xi_cmd(:, k), 'k--', 'LineWidth', 1.2); hold on;
    plot(xi_sl.Time, xi_sl.Data(:, k), 'b-', 'LineWidth', 1.5);
    grid on;
    ylabel(labels{k});
    if k == 1
        title('Soal 4: KUKA youBot Mecanum Tracking (Forward -> Strafe -> Rotate)');
        legend('Command', 'Simulink 4-Wheel PID', 'Location', 'best');
    end
end
xlabel('Time (s)');

csvPath = fullfile('..', 'logs', 'soal4_holonomic_trace.csv');
if exist(csvPath, 'file')
    T = readtable(csvPath);
    cols = {'vx_mps', 'vy_mps', 'wz_radps'};
    for k = 1:3
        subplot(3, 1, k);
        if ismember(cols{k}, T.Properties.VariableNames)
            plot(T.time_s, T.(cols{k}), 'r:', 'LineWidth', 1.5);
        end
    end
    subplot(3, 1, 1);
    legend('Command', 'Simulink 4-Wheel PID', 'CoppeliaSim youBot', 'Location', 'best');
else
    fprintf('Simulink model saved as %s.slx. Run Python Soal 4 to generate %s for overlay.\n', modelName, csvPath);
end
