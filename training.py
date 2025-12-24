import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import Module
import torchvision
from torchvision import transforms
from tqdm.autonotebook import tqdm, trange

from dataloader import UWNetDataSet
from metrics_calculation import calculate_metrics_ssim_psnr, calculate_UIQM
from model import UWnet
from combined_loss import combinedloss

__all__ = [
    "Trainer",
    "setup",
    "training",
]

# TODO: Update config parameter names
# TODO: Add comments to functions


@dataclass
class Trainer:
    model: Module
    opt: torch.optim.Optimizer
    loss: Module

    @torch.enable_grad()
    def train(self, train_dataloader, config, test_dataloader=None):
        device = config.device
        primary_loss_lst = []
        vgg_loss_lst = []
        total_loss_lst = []


        if test_dataloader is not None and config.test:
            UIQM, SSIM, PSNR = self.eval(config, test_dataloader, self.model)
            print(f"[Init Test] UIQM: {np.mean(UIQM):.4f}, "
                  f"SSIM: {np.mean(SSIM):.4f}, "
                  f"PSNR: {np.mean(PSNR):.4f}")

        for epoch in trange(0, config.num_epochs, desc="[Full Loop]", leave=False):
            primary_loss_tmp = 0.0
            vgg_loss_tmp = 0.0
            total_loss_tmp = 0.0


            if epoch > 1 and epoch % config.step_size == 0:
                for param_group in self.opt.param_groups:
                    param_group['lr'] = param_group['lr'] * 0.7


            for inp, label, _ in tqdm(train_dataloader, desc="[Train]", leave=False):
                inp = inp.to(device)
                label = label.to(device)

                self.model.train()
                self.opt.zero_grad()

                out = self.model(inp)
                loss, mse_loss, vgg_loss = self.loss(out, label)

                loss.backward()
                self.opt.step()

                primary_loss_tmp += mse_loss.item()
                vgg_loss_tmp += vgg_loss.item()
                total_loss_tmp += loss.item()


            total_loss_epoch = total_loss_tmp / len(train_dataloader)
            vgg_loss_epoch = vgg_loss_tmp / len(train_dataloader)
            primary_loss_epoch = primary_loss_tmp / len(train_dataloader)

            total_loss_lst.append(total_loss_epoch)
            vgg_loss_lst.append(vgg_loss_epoch)
            primary_loss_lst.append(primary_loss_epoch)


            if epoch % config.print_freq == 0:
                print(
                    f"epoch:[{epoch}]/[{config.num_epochs}], "
                    f"Total loss: {total_loss_epoch:.6f}, "
                    f"Primary (MSE/L1) loss: {primary_loss_epoch:.6f}, "
                    f"VGG loss: {vgg_loss_epoch:.6f}"
                )


            if (config.test is True) and (epoch % config.eval_steps == 0) and (test_dataloader is not None):
                UIQM, SSIM, PSNR = self.eval(config, test_dataloader, self.model)
                print(
                    f"[Eval] Epoch {epoch + 1}: "
                    f"UIQM: {np.mean(UIQM):.4f}, "
                    f"SSIM: {np.mean(SSIM):.4f}, "
                    f"PSNR: {np.mean(PSNR):.4f}"
                )


            if not os.path.exists(config.snapshots_folder):
                os.mkdir(config.snapshots_folder)

            if epoch % config.snapshot_freq == 0:
                ckpt_path = os.path.join(config.snapshots_folder, f"model_epoch_{epoch}.ckpt")
                torch.save(self.model, ckpt_path)

    @torch.no_grad()
    def eval(self, config, test_dataloader, test_model):
        test_model.eval()
        device = config.device


        for i, (img, _, name) in enumerate(test_dataloader):
            with torch.no_grad():
                img = img.to(device)
                generate_img = test_model(img)
                save_path = os.path.join(config.output_images_path, name[0])
                torchvision.utils.save_image(generate_img, save_path)


        SSIM_measures, PSNR_measures = calculate_metrics_ssim_psnr(
            config.output_images_path,
            config.GTr_test_images_path
        )
        UIQM_measures = calculate_UIQM(config.output_images_path)
        return UIQM_measures, SSIM_measures, PSNR_measures


def setup(config):

    if torch.cuda.is_available():
        config.device = f"cuda:{config.cuda_id}" if isinstance(config.cuda_id, int) else "cuda"
    else:
        config.device = "cpu"


    model = UWnet(num_layers=config.num_layers).to(config.device)


    transform = transforms.Compose([
        transforms.Resize((config.resize, config.resize)),
        transforms.ToTensor()
    ])


    train_dataset = UWNetDataSet(
        config.input_images_path,
        config.label_images_path,
        transform,
        is_train=True
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=False
    )
    print("Train Dataset Reading Completed.")


    loss = combinedloss(config)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    trainer = Trainer(model, opt, loss)


    if config.test:
        test_dataset = UWNetDataSet(
            config.test_images_path,
            None,
            transform,
            is_train=False
        )
        test_dataloader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=config.test_batch_size,
            shuffle=False
        )
        print("Test Dataset Reading Completed.")
        return train_dataloader, test_dataloader, model, trainer

    return train_dataloader, None, model, trainer


def training(config):
    """
    入口训练函数（已去除 wandb，只在控制台打印信息和保存模型与输出图像）
    """
    ds_train, ds_test, model, trainer = setup(config)
    trainer.train(ds_train, config, ds_test)
    print("==================")
    print("Training complete!")
    print("==================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()


    parser.add_argument(
        '--input_images_path',
        type=str,
        default="./data/input/",
        help='path of input images(underwater images) default: ./data/input/'
    )
    parser.add_argument(
        '--label_images_path',
        type=str,
        default="./data/label/",
        help='path of label images(clear images) default: ./data/label/'
    )
    parser.add_argument(
        '--test_images_path',
        type=str,
        default="./data/input/",
        help='path of input images(underwater images) for testing default: ./data/input/'
    )
    parser.add_argument(
        '--GTr_test_images_path',
        type=str,
        default="./data/input/",
        help='path of input ground truth images for testing default: ./data/input/'
    )

    parser.add_argument('--test', type=bool, default=True)
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--step_size', type=int, default=400,
                        help="Period of learning rate decay")
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--train_batch_size', type=int, default=1,
                        help="default: 1")
    parser.add_argument('--test_batch_size', type=int, default=1,
                        help="default: 1")
    parser.add_argument('--resize', type=int, default=256,
                        help="resize images, default: 256x256")
    parser.add_argument('--cuda_id', type=int, default=0,
                        help="id of cuda device, default: 0")
    parser.add_argument('--print_freq', type=int, default=1)
    parser.add_argument('--snapshot_freq', type=int, default=2)
    parser.add_argument('--snapshots_folder', type=str, default="./snapshots/")
    parser.add_argument('--output_images_path', type=str, default="./data/output/")
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--eval_steps', type=int, default=1)

    config = parser.parse_args()


    if not os.path.exists(config.snapshots_folder):
        os.mkdir(config.snapshots_folder)
    if not os.path.exists(config.output_images_path):
        os.mkdir(config.output_images_path)

    training(config)
