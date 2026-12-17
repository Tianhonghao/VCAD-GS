import torch
import torch.nn as nn
from scene import GaussianModel
from networks import AppearanceMLP


class EnhancedGaussianModel(GaussianModel):

    def __init__(self, sh_degree, use_neural_appearance=False, appearance_embedding_dim=32):
        super().__init__(sh_degree)

        self.use_neural_appearance = use_neural_appearance
        self.appearance_embedding_dim = appearance_embedding_dim

        if self.use_neural_appearance:
            self._appearance_embedding = torch.empty(0)

            self.appearance_mlp = AppearanceMLP(
                input_dim=appearance_embedding_dim + 3 + 1,
                hidden_dim=64,
                num_layers=3
            ).cuda()

    def create_from_pcd(self, pcd, spatial_lr_scale: float):
        super().create_from_pcd(pcd, spatial_lr_scale)

        if self.use_neural_appearance:
            num_points = self._xyz.shape[0]
            self._appearance_embedding = nn.Parameter(
                torch.randn(num_points, self.appearance_embedding_dim, device="cuda") * 0.1
            )

    def training_setup(self, training_args):
        super().training_setup(training_args)

        if self.use_neural_appearance:
            appearance_params = [
                {'params': [self._appearance_embedding], 'lr': training_args.feature_lr, "name": "appearance_embedding"}
            ]
            return appearance_params
        return []

    def get_appearance_embedding(self):
        if not self.use_neural_appearance:
            raise ValueError("Neural appearance is not enabled")
        return self._appearance_embedding

    def compute_neural_colors(self, view_dirs, distances, indices=None):
        if not self.use_neural_appearance:
            raise ValueError("Neural appearance is not enabled")

        if indices is not None:
            embeddings = self._appearance_embedding[indices]
        else:
            embeddings = self._appearance_embedding

        view_dirs = nn.functional.normalize(view_dirs, dim=-1)

        distances = distances.unsqueeze(-1) / 10.0

        colors = self.appearance_mlp(embeddings, view_dirs, distances)
        return colors

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if len(group["params"]) != 1:
                continue

            group_name = group["name"]
            if group_name in tensors_dict:
                old_param = group['params'][0]
                stored_state = self.optimizer.state.get(old_param, None)
                if stored_state is None:
                    stored_state = {}

                extension_tensor = tensors_dict[group_name]

                new_param = torch.cat((old_param, extension_tensor), dim=0)

                if "exp_avg" in stored_state:
                    if stored_state["exp_avg"].shape[0] == old_param.shape[0]:
                        stored_state["exp_avg"] = torch.cat(
                            (stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                    else:
                        print(f"Warning: Resetting exp_avg for {group_name} due to size mismatch")
                        stored_state["exp_avg"] = torch.zeros_like(new_param)
                else:
                    stored_state["exp_avg"] = torch.zeros_like(new_param)

                if "exp_avg_sq" in stored_state:
                    if stored_state["exp_avg_sq"].shape[0] == old_param.shape[0]:
                        stored_state["exp_avg_sq"] = torch.cat(
                            (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)
                    else:
                        print(f"Warning: Resetting exp_avg_sq for {group_name} due to size mismatch")
                        stored_state["exp_avg_sq"] = torch.zeros_like(new_param)
                else:
                    stored_state["exp_avg_sq"] = torch.zeros_like(new_param)

                if "step" not in stored_state:
                    stored_state["step"] = torch.tensor(0.0, device=new_param.device)

                if old_param in self.optimizer.state:
                    del self.optimizer.state[old_param]

                group["params"][0] = nn.Parameter(new_param.requires_grad_(True))

                self.optimizer.state[group['params'][0]] = stored_state
                optimizable_tensors[group_name] = group["params"][0]
            else:
                optimizable_tensors[group_name] = group["params"][0]

        return optimizable_tensors

    def prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if len(group["params"]) != 1:
                continue

            group_name = group["name"]
            param = group['params'][0]

            print(f"Info: Processing group '{group_name}' with tensor shape {param.shape}, mask shape {mask.shape}")

            if param.shape[0] != mask.shape[0]:
                print(
                    f"Warning: Tensor size mismatch for '{group_name}'. Tensor: {param.shape[0]}, Mask: {mask.shape[0]}")
                if group_name == "appearance_embedding" and self.use_neural_appearance:
                    if param.shape[0] < mask.shape[0]:
                        pad_size = mask.shape[0] - param.shape[0]
                        pad_embedding = torch.randn(pad_size, param.shape[1], device=param.device) * 0.1
                        param = nn.Parameter(torch.cat([param, pad_embedding], dim=0))
                        group['params'][0] = param
                    else:
                        param = nn.Parameter(param[:mask.shape[0]])
                        group['params'][0] = param
                else:
                    continue

            stored_state = self.optimizer.state.get(param, None)
            if stored_state is not None:
                if "exp_avg" in stored_state:
                    if stored_state["exp_avg"].shape[0] == param.shape[0]:
                        stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                    else:
                        print(f"Warning: Resetting exp_avg for {group_name} due to size mismatch during pruning")
                        stored_state["exp_avg"] = torch.zeros_like(param[mask])
                else:
                    stored_state["exp_avg"] = torch.zeros_like(param[mask])

                if "exp_avg_sq" in stored_state:
                    if stored_state["exp_avg_sq"].shape[0] == param.shape[0]:
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]
                    else:
                        print(f"Warning: Resetting exp_avg_sq for {group_name} due to size mismatch during pruning")
                        stored_state["exp_avg_sq"] = torch.zeros_like(param[mask])
                else:
                    stored_state["exp_avg_sq"] = torch.zeros_like(param[mask])

                if "step" not in stored_state:
                    stored_state["step"] = torch.tensor(0.0, device=param.device)

                if param in self.optimizer.state:
                    del self.optimizer.state[param]

                new_param = nn.Parameter((param[mask].requires_grad_(True)))
                group["params"][0] = new_param

                self.optimizer.state[new_param] = stored_state
                optimizable_tensors[group_name] = new_param
            else:
                new_param = nn.Parameter(param[mask].requires_grad_(True))
                group["params"][0] = new_param

                self.optimizer.state[new_param] = {
                    'step': torch.tensor(0.0, device=new_param.device),
                    'exp_avg': torch.zeros_like(new_param),
                    'exp_avg_sq': torch.zeros_like(new_param)
                }
                optimizable_tensors[group_name] = new_param

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling,
                              new_rotation, new_appearance_embedding=None):
        d = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation
        }

        if self.use_neural_appearance and new_appearance_embedding is not None:
            d["appearance_embedding"] = new_appearance_embedding

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        if self.use_neural_appearance and "appearance_embedding" in optimizable_tensors:
            self._appearance_embedding = optimizable_tensors["appearance_embedding"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_clone(self, grads, grad_threshold, scene_extent, iteration=None):
        detailed_debug = iteration in [12000, 40000] if iteration is not None else False

        n_init_points = self.get_xyz.shape[0]
        n_grads = grads.shape[0]

        if detailed_debug:
            print(f"Info: densify_and_clone - points: {n_init_points}, grads: {n_grads} [ITERATION {iteration}]")

        if detailed_debug:
            print(f"\nClone Operation Details:")
            print(f"Gradient threshold: {grad_threshold}")
            print(f"Scene extent: {scene_extent}")
            print(f"Percent dense: {self.percent_dense}")

        if n_grads != n_init_points:
            if detailed_debug:
                print(f"Warning: Gradient size mismatch. Adjusting grads from {n_grads} to {n_init_points}")
            if n_grads > n_init_points:
                grads = grads[:n_init_points]
            else:
                pad_size = n_init_points - n_grads
                grads = torch.cat([grads, torch.zeros(pad_size, grads.shape[1], device=grads.device)], dim=0)

        if self.use_neural_appearance and self._appearance_embedding.shape[0] != n_init_points:
            if detailed_debug:
                print(
                    f"Warning: Appearance embedding size mismatch. Expected {n_init_points}, got {self._appearance_embedding.shape[0]}")
            if self._appearance_embedding.shape[0] < n_init_points:
                pad_size = n_init_points - self._appearance_embedding.shape[0]
                pad_embedding = torch.randn(pad_size, self.appearance_embedding_dim, device="cuda") * 0.1
                self._appearance_embedding = nn.Parameter(
                    torch.cat([self._appearance_embedding, pad_embedding], dim=0)
                )
            else:
                self._appearance_embedding = nn.Parameter(self._appearance_embedding[:n_init_points])

        valid_points_mask = ~torch.isnan(grads).any(dim=1) if grads.shape[1] > 1 else ~torch.isnan(grads).squeeze(-1)
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, valid_points_mask, False)

        current_scaling = self.get_scaling
        if current_scaling.shape[0] != n_init_points:
            if detailed_debug:
                print(f"Warning: Scaling size mismatch. Expected {n_init_points}, got {current_scaling.shape[0]}")
            return

        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(current_scaling,
                                                        dim=1).values <= self.percent_dense * scene_extent)

        if detailed_debug:
            print(f"Points meeting gradient threshold: {(torch.norm(grads, dim=-1) >= grad_threshold).sum().item()}")
            print(
                f"Points meeting size criteria: {(torch.max(current_scaling, dim=1).values <= self.percent_dense * scene_extent).sum().item()}")
            print(f"Final selected points for cloning: {selected_pts_mask.sum().item()}")

        if selected_pts_mask.sum() == 0:
            if detailed_debug:
                print("Info: No points selected for clone")
            return

        if detailed_debug:
            print(f"Info: Cloning {selected_pts_mask.sum()} points")

        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        new_appearance_embedding = None
        if self.use_neural_appearance:
            new_appearance_embedding = self._appearance_embedding[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities,
                                   new_scaling, new_rotation, new_appearance_embedding)

        if detailed_debug:
            print(f"Info: After clone - points: {self.get_xyz.shape[0]}")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2, iteration=None):
        detailed_debug = iteration in [12000, 40000] if iteration is not None else False

        n_init_points = self.get_xyz.shape[0]
        n_grads = grads.shape[0]

        if detailed_debug:
            print(f"Info: densify_and_split - points: {n_init_points}, grads: {n_grads} [ITERATION {iteration}]")

        if detailed_debug:
            print(f"\nSplit Operation Details:")
            print(f"Gradient threshold: {grad_threshold}")
            print(f"Scene extent: {scene_extent}")
            print(f"Split factor N: {N}")

        if n_grads != n_init_points:
            if detailed_debug:
                print(f"info: Gradient size mismatch. Adjusting grads from {n_grads} to {n_init_points}")
            if n_grads > n_init_points:
                grads = grads[:n_init_points]
            else:
                pad_size = n_init_points - n_grads
                grads = torch.cat([grads, torch.zeros(pad_size, grads.shape[1], device=grads.device)], dim=0)

        if self.use_neural_appearance and self._appearance_embedding.shape[0] != n_init_points:
            if detailed_debug:
                print(
                    f"info: Appearance embedding size mismatch. Expected {n_init_points}, got {self._appearance_embedding.shape[0]}")
            if self._appearance_embedding.shape[0] < n_init_points:
                pad_size = n_init_points - self._appearance_embedding.shape[0]
                pad_embedding = torch.randn(pad_size, self.appearance_embedding_dim, device="cuda") * 0.1
                self._appearance_embedding = nn.Parameter(
                    torch.cat([self._appearance_embedding, pad_embedding], dim=0)
                )
            else:
                self._appearance_embedding = nn.Parameter(self._appearance_embedding[:n_init_points])

        valid_points_mask = ~torch.isnan(grads).any(dim=1) if grads.shape[1] > 1 else ~torch.isnan(grads).squeeze(-1)
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, valid_points_mask, False)

        current_scaling = self.get_scaling
        if current_scaling.shape[0] != n_init_points:
            if detailed_debug:
                print(f"Warning: Scaling size mismatch. Expected {n_init_points}, got {current_scaling.shape[0]}")
            return

        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(current_scaling,
                                                        dim=1).values > self.percent_dense * scene_extent)

        if detailed_debug:
            print(f"Points meeting gradient threshold: {(torch.norm(grads, dim=-1) >= grad_threshold).sum().item()}")
            print(
                f"Points meeting size criteria: {(torch.max(current_scaling, dim=1).values > self.percent_dense * scene_extent).sum().item()}")
            print(f"Final selected points for splitting: {selected_pts_mask.sum().item()}")

        if selected_pts_mask.sum() == 0:
            if detailed_debug:
                print("Info: No points selected for split")
            return

        if detailed_debug:
            print(f"Info: Splitting {selected_pts_mask.sum()} points")

        stds = current_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)

        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(current_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)

        new_appearance_embedding = None
        if self.use_neural_appearance:
            new_appearance_embedding = self._appearance_embedding[selected_pts_mask].repeat(N, 1)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity,
                                   new_scaling, new_rotation, new_appearance_embedding)

        prune_filter = torch.cat(
            (selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), dtype=bool, device="cuda")))
        self.prune_points(prune_filter, iteration if detailed_debug else None)

        if detailed_debug:
            print(f"Info: After split - points: {self.get_xyz.shape[0]}")

    def prune_points(self, mask, iteration=None):
        detailed_debug = iteration in [12000, 40000] if iteration is not None else False

        n_points = self.get_xyz.shape[0]
        mask_size = mask.shape[0]

        if detailed_debug:
            print(f"Info: prune_points - points: {n_points}, mask: {mask_size} [ITERATION {iteration}]")

        if self.use_neural_appearance and detailed_debug:
            print(f"Debug: appearance_embedding shape: {self._appearance_embedding.shape}")


        if mask_size != n_points:
            if detailed_debug:
                print(f"info: Mask size mismatch. Expected {n_points}, got {mask_size}")
            if mask_size > n_points:
                mask = mask[:n_points]
            else:
                pad_size = n_points - mask_size
                mask = torch.cat([mask, torch.zeros(pad_size, dtype=bool, device=mask.device)], dim=0)

        if self.use_neural_appearance and self._appearance_embedding.shape[0] != n_points:
            if detailed_debug:
                print(
                    f"Warning: Fixing appearance embedding size from {self._appearance_embedding.shape[0]} to {n_points}")
            if self._appearance_embedding.shape[0] < n_points:
                pad_size = n_points - self._appearance_embedding.shape[0]
                pad_embedding = torch.randn(pad_size, self.appearance_embedding_dim, device="cuda") * 0.1
                self._appearance_embedding = nn.Parameter(
                    torch.cat([self._appearance_embedding, pad_embedding], dim=0)
                )
            else:
                self._appearance_embedding = nn.Parameter(self._appearance_embedding[:n_points])

        valid_points_mask = ~mask

        optimizable_tensors = self.prune_optimizer(valid_points_mask, detailed_debug)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        if self.use_neural_appearance:
            if "appearance_embedding" in optimizable_tensors:
                self._appearance_embedding = optimizable_tensors["appearance_embedding"]
            else:
                self._appearance_embedding = nn.Parameter(self._appearance_embedding[valid_points_mask])

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

        if detailed_debug:
            print(f"Info: After prune - points: {self.get_xyz.shape[0]}")

    def prune_optimizer(self, mask, detailed_debug=False):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if len(group["params"]) != 1:
                continue

            group_name = group["name"]
            param = group['params'][0]

            if detailed_debug:
                print(f"Info: Processing group '{group_name}' with tensor shape {param.shape}, mask shape {mask.shape}")

            if param.shape[0] != mask.shape[0]:
                if detailed_debug:
                    print(
                        f"Warning: Tensor size mismatch for '{group_name}'. Tensor: {param.shape[0]}, Mask: {mask.shape[0]}")
                if group_name == "appearance_embedding" and self.use_neural_appearance:
                    if param.shape[0] < mask.shape[0]:
                        pad_size = mask.shape[0] - param.shape[0]
                        pad_embedding = torch.randn(pad_size, param.shape[1], device=param.device) * 0.1
                        param = nn.Parameter(torch.cat([param, pad_embedding], dim=0))
                        group['params'][0] = param
                    else:
                        param = nn.Parameter(param[:mask.shape[0]])
                        group['params'][0] = param
                else:
                    continue

            stored_state = self.optimizer.state.get(param, None)
            if stored_state is not None:
                if "exp_avg" in stored_state:
                    if stored_state["exp_avg"].shape[0] == param.shape[0]:
                        stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                    else:
                        if detailed_debug:
                            print(f"Warning: Resetting exp_avg for {group_name} due to size mismatch during pruning")
                        stored_state["exp_avg"] = torch.zeros_like(param[mask])
                else:
                    stored_state["exp_avg"] = torch.zeros_like(param[mask])

                if "exp_avg_sq" in stored_state:
                    if stored_state["exp_avg_sq"].shape[0] == param.shape[0]:
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]
                    else:
                        if detailed_debug:
                            print(f"Warning: Resetting exp_avg_sq for {group_name} due to size mismatch during pruning")
                        stored_state["exp_avg_sq"] = torch.zeros_like(param[mask])
                else:
                    stored_state["exp_avg_sq"] = torch.zeros_like(param[mask])

                if "step" not in stored_state:
                    stored_state["step"] = torch.tensor(0.0, device=param.device)

                if param in self.optimizer.state:
                    del self.optimizer.state[param]

                new_param = nn.Parameter((param[mask].requires_grad_(True)))
                group["params"][0] = new_param

                self.optimizer.state[new_param] = stored_state
                optimizable_tensors[group_name] = new_param
            else:
                new_param = nn.Parameter(param[mask].requires_grad_(True))
                group["params"][0] = new_param

                self.optimizer.state[new_param] = {
                    'step': torch.tensor(0.0, device=new_param.device),
                    'exp_avg': torch.zeros_like(new_param),
                    'exp_avg_sq': torch.zeros_like(new_param)
                }
                optimizable_tensors[group_name] = new_param

        return optimizable_tensors

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, iteration=None):
        debug_iterations = [12000, 40000]
        detailed_debug = iteration in debug_iterations if iteration is not None else False

        if detailed_debug:
            print(f"\n{'=' * 60}")
            print(f"DETAILED DEBUG INFO - ITERATION {iteration}")
            print(f"{'=' * 60}")

        current_points = self.get_xyz.shape[0]

        if self.xyz_gradient_accum.shape[0] != current_points:
            if detailed_debug:
                print(
                    f"Warning: Gradient accumulator size mismatch. Resizing from {self.xyz_gradient_accum.shape[0]} to {current_points}")
            self.xyz_gradient_accum = torch.zeros((current_points, 1), device="cuda")
            self.denom = torch.zeros((current_points, 1), device="cuda")
            self.max_radii2D = torch.zeros((current_points), device="cuda")
            return

        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        if grads.shape[0] != current_points:
            if detailed_debug:
                print(
                    f"Warning: Gradient size mismatch after calculation. Expected {current_points}, got {grads.shape[0]}")
            return

        if detailed_debug:
            print(f"Info: Starting densify_and_prune with {current_points} points [ITERATION {iteration}]")

        clone_points_before = self.get_xyz.shape[0]
        self.densify_and_clone(grads, max_grad, extent, iteration if detailed_debug else None)
        clone_points_after = self.get_xyz.shape[0]

        if detailed_debug:
            print(f"\nAfter Clone Operation:")
            print(f"Points before clone: {clone_points_before}")
            print(f"Points after clone: {clone_points_after}")
            print(f"Points added by clone: {clone_points_after - clone_points_before}")

        if clone_points_after > clone_points_before:
            if detailed_debug:
                print(f"Info: Points increased from {clone_points_before} to {clone_points_after} after cloning")
            new_points_count = clone_points_after - clone_points_before
            extended_grads = torch.cat([
                grads,
                torch.zeros(new_points_count, grads.shape[1], device=grads.device)
            ], dim=0)

            if detailed_debug:
                print(f"Extended gradients shape: {extended_grads.shape}")
        else:
            extended_grads = grads

        split_points_before = self.get_xyz.shape[0]
        self.densify_and_split(extended_grads, max_grad, extent, 2, iteration if detailed_debug else None)
        split_points_after = self.get_xyz.shape[0]


        current_points = self.get_xyz.shape[0]
        prune_mask = (self.get_opacity < min_opacity).squeeze()


        if max_screen_size:
            if self.max_radii2D.shape[0] != current_points:
                if detailed_debug:
                    print(
                        f"Warning: max_radii2D size mismatch. Resizing from {self.max_radii2D.shape[0]} to {current_points}")
                if self.max_radii2D.shape[0] < current_points:
                    pad_size = current_points - self.max_radii2D.shape[0]
                    self.max_radii2D = torch.cat([
                        self.max_radii2D,
                        torch.zeros(pad_size, device="cuda")
                    ], dim=0)
                else:
                    self.max_radii2D = self.max_radii2D[:current_points]

            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)


        points_before_prune = self.get_xyz.shape[0]
        self.prune_points(prune_mask, iteration if detailed_debug else None)
        points_after_prune = self.get_xyz.shape[0]

        if detailed_debug:
            print(f"\nFinal Pruning Results:")
            print(f"Points before final prune: {points_before_prune}")
            print(f"Points after final prune: {points_after_prune}")
            print(f"Points removed: {points_before_prune - points_after_prune}")

        torch.cuda.empty_cache()

        final_points = self.get_xyz.shape[0]

        if detailed_debug:
            print(f"\nFinal State After Densification:")
            print(f"Final points count: {final_points}")
            print(f"XYZ shape: {self.get_xyz.shape}")
            print(f"Features DC shape: {self._features_dc.shape}")
            print(f"Features REST shape: {self._features_rest.shape}")
            print(f"Opacity shape: {self._opacity.shape}")
            print(f"Scaling shape: {self._scaling.shape}")
            print(f"Rotation shape: {self._rotation.shape}")
            if self.use_neural_appearance:
                print(f"Appearance embedding shape: {self._appearance_embedding.shape}")
            print(f"Gradient accumulator shape: {self.xyz_gradient_accum.shape}")
            print(f"Denominator shape: {self.denom.shape}")
            print(f"Max radii 2D shape: {self.max_radii2D.shape}")

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        current_points = self.get_xyz.shape[0]

        if self.xyz_gradient_accum.shape[0] != current_points:
            old_accum = self.xyz_gradient_accum
            old_denom = self.denom
            old_radii = self.max_radii2D

            self.xyz_gradient_accum = torch.zeros((current_points, 1), device="cuda")
            self.denom = torch.zeros((current_points, 1), device="cuda")
            self.max_radii2D = torch.zeros((current_points), device="cuda")

            copy_size = min(old_accum.shape[0], current_points)
            if copy_size > 0:
                self.xyz_gradient_accum[:copy_size] = old_accum[:copy_size]
                self.denom[:copy_size] = old_denom[:copy_size]
                self.max_radii2D[:copy_size] = old_radii[:copy_size]

        if update_filter.shape[0] != current_points:
            if update_filter.shape[0] > current_points:
                update_filter = update_filter[:current_points]
            else:
                pad_size = current_points - update_filter.shape[0]
                update_filter = torch.cat(
                    [update_filter, torch.zeros(pad_size, dtype=bool, device=update_filter.device)], dim=0)

        if viewspace_point_tensor.grad is not None:
            grad_size = viewspace_point_tensor.grad.shape[0]
            if grad_size != current_points:
                if grad_size > current_points:
                    grad_norm = torch.norm(viewspace_point_tensor.grad[:current_points, :2], dim=-1, keepdim=True)
                else:
                    pad_size = current_points - grad_size
                    pad_grad = torch.zeros(pad_size, viewspace_point_tensor.grad.shape[1],
                                           device=viewspace_point_tensor.grad.device)
                    full_grad = torch.cat([viewspace_point_tensor.grad, pad_grad], dim=0)
                    grad_norm = torch.norm(full_grad[:, :2], dim=-1, keepdim=True)
            else:
                grad_norm = torch.norm(viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True)

            self.xyz_gradient_accum[update_filter] += grad_norm
            self.denom[update_filter] += 1


from utils.general_utils import build_rotation