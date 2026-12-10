function xdot = soal2_unicycle_rhs(state, kv, kw, v_max, w_max, k_att, k_rep, d0)
% Multi-waypoint (3-target) Unicycle APF dynamics for soal2_p3dx_unicycle.slx
% Matches soal2_obstacle_avoidance.ttt:
%   Targets:   T1 (-1.0, 1.2) -> T2 (0.75, -1.0) -> T3 (1.5, 1.2)
%   Obstacles: Plant1 (-0.2, 0.4), Plant2 (0.8, -0.2)

persistent wp_idx
if isempty(wp_idx)
    wp_idx = 1;
end

targets = [-1.00,  1.20;
            0.75, -1.00;
            1.50,  1.20];

obstacles = [-0.20,  0.40, 0.25;
              0.80, -0.20, 0.25];

x = state(1); y = state(2); th = state(3);

if wp_idx > size(targets, 1)
    xdot = [0; 0; 0];
    return;
end

xg = targets(wp_idx, 1);
yg = targets(wp_idx, 2);
dx = xg - x; dy = yg - y;
dist_g = hypot(dx, dy);

% Advance to next waypoint when within 0.14 m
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

% Hybrid conic-quadratic attractive force (world frame)
F_att = k_att * [dx; dy] / max(dist_g, 0.6);

% Repulsive force + slight tangential swirl from all obstacles
F_rep = [0; 0];
for k = 1:size(obstacles, 1)
    rx = x - obstacles(k, 1);
    ry = y - obstacles(k, 2);
    r_center = hypot(rx, ry);
    d_obs = max(r_center - obstacles(k, 3), 0.05);
    if d_obs < d0
        u_away = [rx; ry] / max(r_center, 1e-6);
        u_tang = [-u_away(2); u_away(1)];
        mag = k_rep * (1/d_obs - 1/d0) * (1/d_obs^2);
        F_rep = F_rep + mag * (u_away + 0.35 * u_tang);
    end
end

F_tot = F_att + F_rep;
th_des = atan2(F_tot(2), F_tot(1));
err_th = atan2(sin(th_des - th), cos(th_des - th));

w = max(-w_max, min(w_max, kw * err_th));
v = max(0, min(v_max, kv * max(dist_g, 0.35) * max(0, cos(err_th))));

xdot = [v * cos(th); v * sin(th); w];
end
