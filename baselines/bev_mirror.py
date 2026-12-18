import torch


def mirror_cameras(
    images: torch.Tensor, projection: torch.Tensor, image_hw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reflect vehicle Y and horizontal image coordinates, then swap the side views."""
    camera_order = [0, 1, 3, 2]
    reflected_images = images[:, camera_order].flip(-1)
    reflected_hw = image_hw[:, camera_order]
    reordered = projection[:, camera_order]
    reflected_projection = reordered.clone()
    width = reflected_hw[..., 1, None]
    reflected_projection[:, :, 0] = (width - 1) * reordered[:, :, 2] - reordered[:, :, 0]
    reflected_projection[..., 1] *= -1
    return reflected_images, reflected_projection, reflected_hw
