import os, csv
import numpy as np
import cv2
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2, fftshift, ifftshift
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

def make_grids(shape):
    M, N = shape
    u = np.arange(-M//2, M//2)
    v = np.arange(-N//2, N//2)
    V, U = np.meshgrid(v, u)
    return np.sqrt(U**2 + V**2)

def freq_filter(img, H):
    F = fftshift(fft2(img))
    out = np.real(ifft2(ifftshift(F * H)))
    return np.clip(out, 0, 1)

def make_grid(images, titles, save_path):
    plt.figure(figsize=(14, 7))
    for i, (img, title) in enumerate(zip(images, titles), 1):
        plt.subplot(2, 4, i)
        plt.imshow(img, cmap='gray', vmin=0, vmax=1)
        plt.title(title, fontsize=10)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

#FILTERS
#lọc thông thấp
def H_ideal_lp(shape, D0):  return (make_grids(shape) <= D0).astype(np.float32)
def H_gauss_lp(shape, D0):  return np.exp(-(make_grids(shape)**2) / (2 * D0 * D0))
def H_butter_lp(shape, D0, n): return 1 / (1 + (make_grids(shape)/(D0+1e-12))**(2*n))

#lọc thông cao
def H_ideal_hp(shape, D0):  return (make_grids(shape) > D0).astype(np.float32)
def H_gauss_hp(shape, D0):  return 1 - np.exp(-(make_grids(shape)**2) / (2 * D0 * D0))
def H_butter_hp(shape, D0, n):
    D = make_grids(shape)
    return 1 / (1 + (D0 / (D + 1e-8))**(2*n))

# MAIN FUNCTION
def run_filters(noisy_path, ref_path=None, D0_values=None, save_dir="results"):
    if D0_values is None:
        D0_values = [10, 20, 40, 60]
    os.makedirs(save_dir, exist_ok=True)
    # Load ảnh nhiễu
    img_noisy = cv2.imread(noisy_path, cv2.IMREAD_GRAYSCALE)
    if img_noisy is None:
        raise FileNotFoundError(f"Không tìm thấy ảnh noisy: {noisy_path}")
    img_noisy = img_noisy.astype(np.float32) / 255.0
    # Load ảnh gốc
    img_ref = None
    if ref_path:
        img_ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
        if img_ref is not None:
            img_ref = img_ref.astype(np.float32) / 255.0
            if img_ref.shape != img_noisy.shape:
                img_ref = cv2.resize(img_ref, (img_noisy.shape[1], img_noisy.shape[0]))
        else:
            print(">> Không tìm thấy ảnh tham chiếu!")
            img_ref = None

    # print PSNR/SSIM
    if img_ref is not None:
        print("\n>> ẢNH NHIỄU BAN ĐẦU:")
        print(f"PSNR = {psnr(img_ref, img_noisy, data_range=1.0):.3f}")
        print(f"SSIM = {ssim(img_ref, img_noisy, data_range=1.0):.4f}")
    # CSV
    csv_path = os.path.join(save_dir, "metrics.csv")
    fcsv = open(csv_path, "w", newline="")
    writer = csv.writer(fcsv)
    writer.writerow(["Filter", "D0", "PSNR", "SSIM"])
    # Filter order
    filter_names = [
        "ideal_lp", "gauss_lp", "butter2_lp", "butter4_lp",
        "ideal_hp", "gauss_hp", "butter2_hp", "butter4_hp"
    ]
    titles = [
        "Ideal LPF", "Gaussian LPF", "Butter LPF n=2", "Butter LPF n=4",
        "Ideal HPF", "Gaussian HPF", "Butter HPF n=2", "Butter HPF n=4"
    ]
    # LOOP MỖI D0
    for D0 in D0_values:
        print(f"\n D0 = {D0}:")
        D0_dir = os.path.join(save_dir, f"D0_{D0}")
        os.makedirs(D0_dir, exist_ok=True)
        # tạo mặt nạ
        filters = {
            "ideal_lp":  H_ideal_lp(img_noisy.shape, D0),
            "gauss_lp":  H_gauss_lp(img_noisy.shape, D0),
            "butter2_lp": H_butter_lp(img_noisy.shape, D0, 2),
            "butter4_lp": H_butter_lp(img_noisy.shape, D0, 4),
            "ideal_hp":  H_ideal_hp(img_noisy.shape, D0),
            "gauss_hp":  H_gauss_hp(img_noisy.shape, D0),
            "butter2_hp": H_butter_hp(img_noisy.shape, D0, 2),
            "butter4_hp": H_butter_hp(img_noisy.shape, D0, 4),
        }
        results = {}
        # Áp dụng các bộ lọc
        for name in filter_names:
            out = freq_filter(img_noisy, filters[name])
            results[name] = out
            cv2.imwrite(os.path.join(D0_dir, f"{name}.png"),
                        (out * 255).astype(np.uint8))
            if img_ref is not None:
                P = psnr(img_ref, out, data_range=1.0)
                S = ssim(img_ref, out, data_range=1.0)
                writer.writerow([name, D0, P, S])
                if "lp" in name:
                    print(f"{name:12s}  PSNR={P:.3f}  SSIM={S:.4f}")
        # Lưu lưới ảnh ngoài thư mục D0
        grid_imgs = [results[n] for n in filter_names]
        grid_out = os.path.join(save_dir, f"grid_D0_{D0}.png")
        make_grid(grid_imgs, titles, grid_out)
    fcsv.close()
    print(f"\n>> Đã lưu CSV tại: {csv_path}")
    print(f">> Hoàn tất. Kết quả trong thư mục: {save_dir}")

# Run
if __name__ == "__main__":
    run_filters(
        noisy_path="img/nhieu_vua.png",
        ref_path="img/goc.png",
        D0_values=[10, 20, 40, 60],
        save_dir="output"
    )
