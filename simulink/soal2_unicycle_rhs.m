function xdot = soal2_unicycle_rhs(state, xg, yg, ox, oy, kv, kw, v_max, w_max, k_att, k_rep, d0)
% Helper dynamics function for soal2_p3dx_unicycle.slx
x = state(1); y = state(2); th = state(3);

dx = xg - x; dy = yg - y;
dist_g = hypot(dx, dy);
if dist_g < 0.08
    xdot = [0; 0; 0];
    return;
end

% Attractive force (world frame)
F_att = k_att * [dx; dy] / max(dist_g, 0.5);

% Repulsive force from obstacle
rx = x - ox; ry = y - oy;
d_obs = max(hypot(rx, ry) - 0.25, 0.05);
if d_obs < d0
    F_rep = k_rep * (1/d_obs - 1/d0) * (1/d_obs^2) * ([rx; ry] / max(hypot(rx, ry), 1e-6));
else
    F_rep = [0; 0];
end

F_tot = F_att + F_rep;
th_des = atan2(F_tot(2), F_tot(1));
err_th = atan2(sin(th_des - th), cos(th_des - th));

w = max(-w_max, min(w_max, kw * err_th));
v = max(0, min(v_max, kv * dist_g * max(0, cos(err_th))));

xdot = [v * cos(th); v * sin(th); w];
end
