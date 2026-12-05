"""Rotation representations. Quaternions are (w, x, y, z).

The 6D representation is the first two columns of the rotation matrix. It is continuous, so a
network regresses it better than quaternions (Zhou et al. 2019, https://arxiv.org/abs/1812.07035).
"""

import torch


def quat_to_6d(quat: torch.Tensor) -> torch.Tensor:
    """quat: ... 4 -> ... 6"""
    w, x, y, z = quat.unbind(-1)
    col0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], dim=-1)
    col1 = torch.stack([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], dim=-1)
    return torch.cat([col0, col1], dim=-1)


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """R: ... 3 3 -> ... 4. Computes the four candidate solutions and takes the best conditioned one."""
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    q_abs = torch.sqrt(torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
                                    1 - m00 + m11 - m22, 1 - m00 - m11 + m22], dim=-1).clamp(min=0))  # fmt: skip
    d21, d02, d10 = R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]
    s10, s02, s21 = R[..., 1, 0] + R[..., 0, 1], R[..., 0, 2] + R[..., 2, 0], R[..., 2, 1] + R[..., 1, 2]
    candidates = torch.stack([torch.stack([q_abs[..., 0] ** 2, d21, d02, d10], dim=-1),
                              torch.stack([d21, q_abs[..., 1] ** 2, s10, s02], dim=-1),
                              torch.stack([d02, s10, q_abs[..., 2] ** 2, s21], dim=-1),
                              torch.stack([d10, s02, s21, q_abs[..., 3] ** 2], dim=-1)], dim=-2)  # ... 4 4  # fmt: skip
    candidates = candidates / (2 * q_abs.unsqueeze(-1).clamp(min=1e-8))
    best = q_abs.argmax(dim=-1)[..., None, None].expand(*candidates.shape[:-2], 1, 4)
    quat = candidates.gather(-2, best).squeeze(-2)
    return quat / quat.norm(dim=-1, keepdim=True)


def sixd_to_quat(sixd: torch.Tensor) -> torch.Tensor:
    """sixd: ... 6 -> ... 4. Gram-Schmidt makes the two columns orthonormal first."""
    a1, a2 = sixd[..., :3], sixd[..., 3:]
    b1 = a1 / a1.norm(dim=-1, keepdim=True)
    a2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = a2 / a2.norm(dim=-1, keepdim=True)
    b3 = torch.cross(b1, b2, dim=-1)
    return rotmat_to_quat(torch.stack([b1, b2, b3], dim=-1))


def quat_conj(quat: torch.Tensor) -> torch.Tensor:
    """Inverse rotation of a unit quaternion. ... 4 -> ... 4"""
    return quat * quat.new_tensor([1.0, -1.0, -1.0, -1.0])


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product: the rotation b, then the rotation a. ... 4, ... 4 -> ... 4"""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], dim=-1)  # fmt: skip


def quat_rotate(quat: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotates the vectors v by the unit quaternions. ... 4, ... 3 -> ... 3"""
    w, xyz = quat[..., :1], quat[..., 1:]
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)
