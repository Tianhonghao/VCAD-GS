import os
from inference import save_state, write_run, predict, perceptual, validation_mode
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene
from enhanced_gaussian_model import EnhancedGaussianModel
from networks import RefinementUNet
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import lpips

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    if (checkpoint or checkpoint_iterations) and (opt.use_neural_appearance or opt.use_refinement_net):
        raise ValueError("Neural variants support inference snapshots only. Omit resume/checkpoint flags.")
    if opt.decode_rgb and not opt.use_neural_appearance:
        raise ValueError("--decode_rgb requires --use_neural_appearance")
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)

    gaussians = EnhancedGaussianModel(
        dataset.sh_degree,
        use_neural_appearance=opt.use_neural_appearance,
        appearance_embedding_dim=opt.appearance_embedding_dim
    )

    refinement_net = None
    if opt.use_refinement_net:
        refinement_net = RefinementUNet().cuda()

    gaussians.decode_rgb = opt.decode_rgb
    scene = Scene(dataset, gaussians)
    write_run(scene, dataset, opt, pipe)

    gaussians.training_setup(opt)
    l = [
        {'params': [gaussians._xyz], 'lr': opt.position_lr_init * gaussians.spatial_lr_scale, "name": "xyz"},
        {'params': [gaussians._features_dc], 'lr': opt.feature_lr, "name": "f_dc"},
        {'params': [gaussians._features_rest], 'lr': opt.feature_lr / 20.0, "name": "f_rest"},
        {'params': [gaussians._opacity], 'lr': opt.opacity_lr, "name": "opacity"},
        {'params': [gaussians._scaling], 'lr': opt.scaling_lr, "name": "scaling"},
        {'params': [gaussians._rotation], 'lr': opt.rotation_lr, "name": "rotation"}
    ]

    if opt.use_neural_appearance:
        neural_params = gaussians.training_setup(opt)
        l.extend(neural_params)
        l.append({'params': gaussians.appearance_mlp.parameters(), 'lr': opt.neural_lr, "name": "appearance_mlp"})

    if opt.use_refinement_net:
        l.append({'params': refinement_net.parameters(), 'lr': opt.neural_lr, "name": "refinement_net"})

    optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
    gaussians.optimizer = optimizer

    lpips_evaluator = lpips.LPIPS(net='alex').cuda().eval()

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        optimizer = gaussians.optimizer

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_near_loss_for_log = 0.0
    ema_neural_loss_for_log = 0.0
    display_interval = 10

    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    with torch.no_grad():
                        raw_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                        if opt.use_refinement_net and refinement_net is not None:
                            net_image = predict(refinement_net, raw_image)
                        else:
                            net_image = raw_image
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2,
                                                                                                               0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        if iteration % 1000 == 0 and not opt.use_neural_appearance:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, iteration=iteration)
        raw_image, viewspace_point_tensor, visibility_filter, radii, depth_map = render_pkg["render"], render_pkg[
            "viewspace_points"], \
            render_pkg["visibility_filter"], render_pkg["radii"], render_pkg["depth_map"]

        if opt.use_refinement_net and refinement_net is not None:
            refined_image = refinement_net(raw_image.unsqueeze(0)).squeeze(0)
            final_image = refined_image
        else:
            final_image = raw_image

        gt_image = viewpoint_cam.original_image.cuda()

        Ll1 = l1_loss(final_image, gt_image)
        ssim_value = ssim(final_image, gt_image)
        base_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        with torch.no_grad():
            lpips_value = perceptual(lpips_evaluator, final_image, gt_image)

        extra_loss = torch.zeros((), device=final_image.device)
        neural_loss = torch.zeros((), device=final_image.device)

        if opt.use_refinement_net and refinement_net is not None and iteration > opt.warmup_iterations:
            raw_loss = l1_loss(raw_image, gt_image)
            neural_loss += opt.refinement_weight * raw_loss

        if opt.detect_near_objects and opt.near_enhance:
            visible_depth = depth_map[visibility_filter]
            if visible_depth.numel() > 0:
                near_mask_points = visible_depth < opt.near_threshold
                near_depth_values = visible_depth[near_mask_points]
                if near_depth_values.numel() > opt.near_loss_max_points:
                    idx = torch.randperm(near_depth_values.numel(), device=near_depth_values.device)[
                          :opt.near_loss_max_points]
                    near_depth_values = near_depth_values[idx]
                if near_depth_values.numel() > 3:
                    sorted_depth, _ = torch.sort(near_depth_values)
                    depth_diff = sorted_depth[1:] - sorted_depth[:-1]
                    depth_smooth_loss = depth_diff.abs().mean()
                    extra_loss = extra_loss + opt.near_depth_smooth_weight * depth_smooth_loss

        if opt.use_neural_appearance and iteration > opt.warmup_iterations:
            embedding_reg = torch.mean(gaussians._appearance_embedding ** 2)
            neural_loss += 0.001 * embedding_reg

        total_loss = base_loss + extra_loss + neural_loss
        total_loss.backward()

        if opt.detect_near_objects and opt.near_enhance:
            with torch.no_grad():
                all_dist = torch.norm(gaussians.get_xyz - viewpoint_cam.camera_center, dim=1)
                near_idx_all = (all_dist < opt.near_threshold)
                if near_idx_all.any():
                    boost = opt.near_grad_boost
                    param_list = [gaussians._xyz, gaussians._scaling]
                    if not opt.use_neural_appearance:
                        param_list.extend([gaussians._features_dc, gaussians._features_rest])
                    else:
                        param_list.append(gaussians._appearance_embedding)

                    for param in param_list:
                        if hasattr(param, "grad") and param.grad is not None:
                            param.grad[near_idx_all] *= boost

        iter_end.record()

        with torch.no_grad():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            ema_loss_for_log = 0.4 * total_loss.item() + 0.6 * ema_loss_for_log
            ema_near_loss_for_log = 0.4 * float(extra_loss) + 0.6 * ema_near_loss_for_log
            ema_neural_loss_for_log = 0.4 * float(neural_loss) + 0.6 * ema_neural_loss_for_log

            if iteration in [12000, 40000]:
                print(f"\n[ITER {iteration}] Training Progress: {iteration}/{opt.iterations}")
                print(f"[ITER {iteration}] Total Loss (EMA): {ema_loss_for_log:.7f}")
                print(f"[ITER {iteration}] Near Enhancement Loss (EMA): {ema_near_loss_for_log:.6f}")
                print(f"[ITER {iteration}] Neural Loss (EMA): {ema_neural_loss_for_log:.6f}")
            else:
                if iteration % display_interval == 0:
                    percent = iteration / float(opt.iterations) * 100.0
                    print(f"Training: {percent:6.2f}% ({iteration}/{opt.iterations}) Loss={ema_loss_for_log:.7f}",
                          end='\r', flush=True)

            if iteration == opt.iterations:
                print()

            if tb_writer:
                tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
                tb_writer.add_scalar('train_loss_patches/total_loss', total_loss.item(), iteration)
                tb_writer.add_scalar('train_loss_patches/neural_loss', float(neural_loss), iteration)
                tb_writer.add_scalar('train_metrics/ssim', ssim_value.item(), iteration)
                tb_writer.add_scalar('train_metrics/lpips', lpips_value.item(), iteration)

            with validation_mode(refinement_net):
                training_report(tb_writer, iteration, Ll1, total_loss, l1_loss, iter_start.elapsed_time(iter_end),
                                testing_iterations, scene, render, (pipe, background), lpips_evaluator, refinement_net, opt)

            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                save_state(scene, iteration, refinement_net)

            if iteration < opt.densify_until_iter:
                current_points = gaussians.get_xyz.shape[0]

                if radii.shape[0] == current_points and gaussians.max_radii2D.shape[0] == current_points:
                    gaussians.max_radii2D[visibility_filter] = torch.max(
                        gaussians.max_radii2D[visibility_filter],
                        radii[visibility_filter]
                    )

                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold,
                                                iteration)

                if iteration % opt.opacity_reset_interval == 0 or (
                        dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")


def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene, renderFunc,
                    renderArgs, lpips_evaluator=None, refinement_net=None, opt=None):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    if iteration in testing_iterations:
        if lpips_evaluator is None:
            lpips_evaluator = lpips.LPIPS(net='alex').cuda().eval()

        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train',
                               'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in
                                           range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0
                lpips_test = 0.0

                for idx, viewpoint in enumerate(config['cameras']):
                    with torch.no_grad():
                        raw_image = renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"]
                        if opt and opt.use_refinement_net and refinement_net is not None:
                            image = refinement_net(raw_image.unsqueeze(0)).squeeze(0)
                        else:
                            image = raw_image

                    image = torch.clamp(image, 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)

                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name),
                                             image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name),
                                                 gt_image[None], global_step=iteration)

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image[None], gt_image[None]).mean().double()
                    ssim_test += ssim(image, gt_image).mean().double()

                    with torch.no_grad():
                        lpips_test += perceptual(lpips_evaluator, image, gt_image).double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                lpips_test /= len(config['cameras'])

                print("\n[ITER {}] Evaluating {}: L1 {:.6f} PSNR {:.4f} SSIM {:.4f} LPIPS {:.4f}".format(
                    iteration, config['name'], l1_test, psnr_test, ssim_test, lpips_test))

                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/metrics - ssim', ssim_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/metrics - lpips', lpips_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[12_000, 40_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[12_000, 40_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations,
             args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
    print("\nTraining complete.")
