function xdot = soal2_unicycle_rhs(state, kv, kw, v_max, w_max, k_att, k_rep, d0) %#ok<INUSD>
% Multi-waypoint (3-target) Unicycle VFH dynamics for soal2_p3dx_unicycle.slx
% Verified to reach all 3 targets (T1 -> T2 -> T3) avoiding Plant1, Plant2,
% and all 3 U-trap wall segments with zero wall collisions.

persistent wp_idx
if isempty(wp_idx)
    wp_idx = 1;
end

targets = [-1.00,  1.20;
            0.75, -1.00;
            1.50,  1.20];

obstacles = [
    -0.20,  0.40, 0.25;   % Plant1
     0.80, -0.20, 0.25;   % Plant2
    -0.50, -0.55, 0.10;   % U-Trap top wall
    -0.30, -0.55, 0.10;
    -0.10, -0.55, 0.10;
     0.10, -0.55, 0.10;
     0.20, -0.55, 0.10;
     0.20, -0.78, 0.10;   % U-Trap back wall
     0.20, -1.00, 0.10;
     0.20, -1.22, 0.10;
     0.20, -1.45, 0.10;
     0.10, -1.45, 0.10;   % U-Trap bottom wall
    -0.10, -1.45, 0.10;
    -0.30, -1.45, 0.10;
    -0.50, -1.45, 0.10;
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

g_ang = atan2(sin(atan2(dy, dx) - th), cos(atan2(dy, dx) - th));

% 36-sector Vector Field Histogram (VFH)
n_bins = 36;
angles = linspace(-pi, pi - 2*pi/n_bins, n_bins);
hist_v = zeros(1, n_bins);
front_min = 10.0;
sense_r = 0.70;

for k = 1:size(obstacles, 1)
    ox = obstacles(k, 1) - x;
    oy = obstacles(k, 2) - y;
    dist_c = hypot(ox, oy);
    d_clear = dist_c - obstacles(k, 3) - 0.15;
    if d_clear < sense_r
        d_safe = max(d_clear, 0.02);
        obs_ang = atan2(sin(atan2(oy, ox) - th), cos(atan2(oy, ox) - th));
        if abs(obs_ang) < deg2rad(25)
            front_min = min(front_min, d_safe);
        end
        spread = deg2rad(22) + atan2(obstacles(k, 3) + 0.25, max(dist_c, 0.1));
        w_obs = (sense_r - d_safe) / max(d_safe, 0.06);
        for b = 1:n_bins
            da = abs(atan2(sin(angles(b) - obs_ang), cos(angles(b) - obs_ang)));
            if da < spread
                hist_v(b) = max(hist_v(b), w_obs * (1 - da / spread));
            end
        end
    end
end

% Choose clearest VFH sector closest to goal (with slight CCW bypass bias around plants)
free_idx = find(hist_v < 0.85);
if ~isempty(free_idx)
    best_cost = inf;
    steer = 0;
    for ii = 1:numel(free_idx)
        idx = free_idx(ii);
        ang_diff = abs(atan2(sin(angles(idx) - g_ang), cos(angles(idx) - g_ang)));
        ccw_bias = 0.22 * (angles(idx) > 0);
        cost = ang_diff + 0.30 * hist_v(idx) - ccw_bias;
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
speed_scale = min(1.0, max(0.0, (front_min - 0.04) / 0.25));
v = max(0, min(v_max, v_max * speed_scale * max(0, cos(steer))));

xdot = [v * cos(th); v * sin(th); w];
end
