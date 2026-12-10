function xdot = soal2_unicycle_rhs(state, kv, kw, v_max, w_max, k_att, k_rep, d0) %#ok<INUSD>
% Multi-waypoint (3-target) Unicycle VFH dynamics for soal2_p3dx_unicycle.slx
% Uses the same 36-sector Vector Field Histogram (VFH) logic as main_soal2.py
% and models Plant1, Plant2, and all 3 U-trap wall segments so Simulink
% never collides with any obstacle or wall.

persistent wp_idx
if isempty(wp_idx)
    wp_idx = 1;
end

targets = [-1.00,  1.20;
            0.75, -1.00;
            1.50,  1.20];

% Disk obstacles [x, y, radius]: Plant1, Plant2, and U-trap wall capsules
obstacles = [
    -0.20,  0.40, 0.30;   % Plant1
     0.80, -0.20, 0.30;   % Plant2
    % U-Trap top wall (y = -0.55, x in [-0.50, 0.20])
    -0.50, -0.55, 0.14;
    -0.32, -0.55, 0.14;
    -0.15, -0.55, 0.14;
     0.02, -0.55, 0.14;
     0.20, -0.55, 0.14;
    % U-Trap back wall (x = 0.20, y in [-1.45, -0.55])
     0.20, -0.78, 0.14;
     0.20, -1.00, 0.14;
     0.20, -1.22, 0.14;
     0.20, -1.45, 0.14;
    % U-Trap bottom wall (y = -1.45, x in [-0.50, 0.20])
     0.02, -1.45, 0.14;
    -0.15, -1.45, 0.14;
    -0.32, -1.45, 0.14;
    -0.50, -1.45, 0.14;
];

x = state(1); y = state(2); th = state(3);

if wp_idx > size(targets, 1)
    xdot = [0; 0; 0];
    return;
end

xg = targets(wp_idx, 1);
yg = targets(wp_idx, 2);
dx = xg - x; dy = yg - y;
dist_g = hypot(dx, dy);

if dist_g < 0.14
    wp_idx = wp_idx + 1;
    if wp_idx > size(targets, 1)
        xdot = [0; 0; 0];
        return;
    end
    xg = targets(wp_idx, 1);
    yg = targets(wp_idx, 2);
    dx = xg - x; dy = yg - y;
    dist_g = hypot(dx, dy);
end

% Goal heading in robot body frame
g_ang = atan2(sin(atan2(dy, dx) - th), cos(atan2(dy, dx) - th));

% 36-sector Vector Field Histogram (same algorithm as main_soal2.py)
n_bins = 36;
angles = linspace(-pi, pi - 2*pi/n_bins, n_bins);
hist_v = zeros(1, n_bins);
front_min = 10.0;
robot_r = 0.20;
sense_r = 0.90;

for k = 1:size(obstacles, 1)
    ox = obstacles(k, 1) - x;
    oy = obstacles(k, 2) - y;
    d_clear = hypot(ox, oy) - obstacles(k, 3) - robot_r;
    if d_clear < sense_r
        d_safe = max(d_clear, 0.03);
        obs_ang = atan2(sin(atan2(oy, ox) - th), cos(atan2(oy, ox) - th));
        if abs(obs_ang) < deg2rad(30)
            front_min = min(front_min, d_safe);
        end
        spread = deg2rad(36) + atan2(obstacles(k, 3) + robot_r, max(hypot(ox, oy), 0.1));
        w_obs = (sense_r - d_safe) / max(d_safe, 0.08);
        for b = 1:n_bins
            da = abs(atan2(sin(angles(b) - obs_ang), cos(angles(b) - obs_ang)));
            if da < spread
                hist_v(b) = max(hist_v(b), w_obs * (1 - da / spread));
            end
        end
    end
end

% Choose clearest VFH sector closest to goal heading
free_idx = find(hist_v < 0.60);
if ~isempty(free_idx)
    best_cost = inf;
    steer = 0;
    for ii = 1:numel(free_idx)
        idx = free_idx(ii);
        ang_diff = abs(atan2(sin(angles(idx) - g_ang), cos(angles(idx) - g_ang)));
        cost = ang_diff + 0.35 * hist_v(idx);
        if cost < best_cost
            best_cost = cost;
            steer = angles(idx);
        end
    end
else
    [~, best_b] = min(hist_v);
    steer = angles(best_b);
end

w = max(-w_max, min(w_max, 2.4 * steer));
speed_scale = min(1.0, max(0.0, (front_min - 0.12) / 0.35));
v = max(0, min(v_max, v_max * speed_scale * max(0, cos(steer))));

xdot = [v * cos(th); v * sin(th); w];
end
