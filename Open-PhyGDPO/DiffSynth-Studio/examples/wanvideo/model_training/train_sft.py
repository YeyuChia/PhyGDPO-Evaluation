import torch

from diffsynth.trainers.utils import (
    ModelLogger_Steps_Resume,
    VideoDataset,
    launch_training_task_steps_resume,
    wan_parser,
)
from train_PhyGDPO import WanTrainingModule


class WanSFTTrainingModule(WanTrainingModule):
    def forward(self, data):
        frames = data["video"]
        positive = {"prompt": data["prompt"]}
        negative = {}
        shared = {
            "input_video": frames,
            "height": frames[0].height,
            "width": frames[0].width,
            "num_frames": len(frames),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "seed": torch.randint(0, 1000000, (1,)).item(),
        }
        for unit in self.pipe.units:
            shared, positive, negative = self.pipe.unit_runner(
                unit, self.pipe, shared, positive, negative
            )
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        timestep = torch.randint(0, self.pipe.scheduler.num_train_timesteps, (1,))
        return self.pipe.training_loss_timestep(timestep, **models, **shared, **positive)


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()
    if args.lora_base_model != "dit" or args.trainable_models or args.extra_inputs:
        parser.error("This entry point trains only a T2V DiT LoRA.")
    if args.gradient_accumulation_steps != 1:
        parser.error("Use gradient accumulation 1 so checkpoints count optimizer updates.")
    dataset = VideoDataset(args=args)
    model = WanSFTTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        skip_download=args.skip_download,
    )
    logger = ModelLogger_Steps_Resume(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        save_every_steps=args.save_every_steps,
        log_every_steps=args.log_every_steps,
    )
    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    launch_training_task_steps_resume(
        dataset, model, logger, optimizer, scheduler,
        total_training_steps=args.total_training_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
