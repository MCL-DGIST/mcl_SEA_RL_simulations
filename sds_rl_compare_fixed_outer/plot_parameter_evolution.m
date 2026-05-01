function plot_parameter_evolution(results, controllers)
% PLOT_PARAMETER_EVOLUTION  Show how policy-commanded parameters change
% over the course of a single evaluation episode for each controller.
%
% For each controller: 3 rows
%   Row 1: u_ref (torque command) — policy raw + rate-limited applied
%   Row 2: p1 — controller-specific inner param 1
%   Row 3: p2 — controller-specific inner param 2

    n_ctrl = length(controllers);
    colors = {[0.80 0.20 0.20], [0.20 0.70 0.40]};
    param_names = {
        'PD_cascade',  {'K_p^{inner}', 'K_d^{inner}'};
        'SDS_cascade', {'\omega_n',    '\zeta'}
    };
    
    figure('Position', [100 100 1200 700]);
    
    for c = 1:n_ctrl
        name = controllers{c};
        traj = results.(name).traj_seed1{1};
        
        % Find param name row
        idx = find(strcmp(param_names(:, 1), name));
        pnames = param_names{idx, 2};
        
        % ---- u_ref ----
        subplot(3, n_ctrl, c);
        hold on;
        plot(traj.t, traj.u_ref, ':', 'Color', [0.6 0.6 0.6], ...
             'LineWidth', 1.2, 'DisplayName', 'target');
        plot(traj.t, traj.u_ref_applied, 'LineWidth', 1.8, ...
             'Color', colors{c}, 'DisplayName', 'applied (rate-lim)');
        ylabel('u_{ref} [Nm]', 'FontSize', 10);
        title(sprintf('%s', strrep(name, '_', ' ')), 'FontSize', 12, 'FontWeight', 'bold');
        legend('Location', 'best', 'FontSize', 8);
        grid on;
        ylim([-2.2, 2.2]);
        
        % ---- p1 (Kp_inner or wn) ----
        subplot(3, n_ctrl, n_ctrl + c);
        hold on;
        plot(traj.t, traj.p1_target, ':', 'Color', [0.6 0.6 0.6], ...
             'LineWidth', 1.2, 'DisplayName', 'target');
        plot(traj.t, traj.p1_applied, 'LineWidth', 1.8, ...
             'Color', colors{c}, 'DisplayName', 'applied');
        ylabel(pnames{1}, 'FontSize', 10);
        legend('Location', 'best', 'FontSize', 8);
        grid on;
        
        % ---- p2 (Kd_inner or zeta) ----
        subplot(3, n_ctrl, 2*n_ctrl + c);
        hold on;
        plot(traj.t, traj.p2_target, ':', 'Color', [0.6 0.6 0.6], ...
             'LineWidth', 1.2, 'DisplayName', 'target');
        plot(traj.t, traj.p2_applied, 'LineWidth', 1.8, ...
             'Color', colors{c}, 'DisplayName', 'applied');
        ylabel(pnames{2}, 'FontSize', 10);
        xlabel('Time [s]', 'FontSize', 10);
        legend('Location', 'best', 'FontSize', 8);
        grid on;
    end
    
    sgtitle('Parameter Evolution During Trained-Policy Episode', 'FontSize', 13);
    saveas(gcf, 'fig_parameter_evolution.png');
end
