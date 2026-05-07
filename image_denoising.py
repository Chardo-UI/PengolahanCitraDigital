import numpy as np
import cv2
from PIL import Image
from skimage.metrics import structural_similarity as ssim_sk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# =============================================================================
# FUNGSI UTILITY
# =============================================================================

def load_image(path: str, grayscale: bool = False) -> np.ndarray:
    """Memuat gambar dari path, kembalikan array numpy (RGB atau grayscale)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan: {path}")
    if grayscale:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_to_match(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Resize src agar ukurannya sama dengan ref."""
    return cv2.resize(src, (ref.shape[1], ref.shape[0]))


# =============================================================================
# FUNGSI EVALUASI
# =============================================================================

def compute_mse(img: np.ndarray, ref: np.ndarray) -> float:
    """
    Mean Squared Error (MSE):
        MSE = (1 / MN) * sum_i sum_j [f(i,j) - g(i,j)]^2
    Semakin kecil MSE, semakin baik kualitas citra.
    """
    a = img.astype(np.float64)
    b = ref.astype(np.float64)
    return float(np.mean((a - b) ** 2))


def compute_psnr(img: np.ndarray, ref: np.ndarray) -> float:
    """
    Peak Signal-to-Noise Ratio (PSNR):
        PSNR = 10 * log10(MAX_I^2 / MSE)
    MAX_I = 255 untuk citra 8-bit.
    Semakin tinggi PSNR (dB), semakin baik kualitas citra.
    """
    mse_val = compute_mse(img, ref)
    if mse_val == 0:
        return float('inf')
    max_pixel = 255.0
    return 10.0 * np.log10((max_pixel ** 2) / mse_val)


def compute_snr(img: np.ndarray, ref: np.ndarray) -> float:
    """
    Signal-to-Noise Ratio (SNR):
        SNR = 10 * log10(P_signal / P_noise)
    P_signal = mean(ref^2), P_noise = MSE(img, ref)
    """
    signal_power = np.mean(ref.astype(np.float64) ** 2)
    noise_power = compute_mse(img, ref)
    if noise_power == 0:
        return float('inf')
    return 10.0 * np.log10(signal_power / noise_power)


def compute_ssim(img: np.ndarray, ref: np.ndarray, color: bool = False) -> float:
    """
    Structural Similarity Index (SSIM):
        SSIM(x,y) = [l(x,y)]^alpha * [c(x,y)]^beta * [s(x,y)]^gamma
    l = luminance, c = contrast, s = structure comparison.
    Rentang: -1 s/d 1. Nilai mendekati 1 = lebih mirip referensi.
    """
    if color:
        return float(ssim_sk(img, ref, channel_axis=2, data_range=255))
    return float(ssim_sk(img, ref, data_range=255))


def evaluate_all(img: np.ndarray, ref: np.ndarray, color: bool = False) -> dict:
    """Hitung semua metrik sekaligus dan kembalikan sebagai dict."""
    return {
        "MSE":  compute_mse(img, ref),
        "PSNR": compute_psnr(img, ref),
        "SNR":  compute_snr(img, ref),
        "SSIM": compute_ssim(img, ref, color=color),
    }


# =============================================================================
# FUNGSI DENOISING
# =============================================================================

def apply_bilateral_filter(img: np.ndarray,
                            d: int = 9,
                            sigma_color: float = 75,
                            sigma_space: float = 75) -> np.ndarray:
    """
    Bilateral Filter:
    Memfilter noise sambil mempertahankan tepi.
    Bobot kernel: gabungan domain spasial dan kemiripan intensitas.
        w(i,j,k,l) = exp(-||p-q||^2 / (2*sigma_s^2)) * exp(-||I_p - I_q||^2 / (2*sigma_r^2))
    Cocok untuk Gaussian noise / haze pada citra berwarna.
    """
    return cv2.bilateralFilter(img, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def apply_median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Median Filter:
    Mengganti setiap piksel dengan nilai median dari neighborhood-nya.
        g(x,y) = median { f(x+i, y+j) | (i,j) in W }
    Sangat efektif untuk Salt & Pepper noise.
    """
    return cv2.medianBlur(img, ksize)


def apply_gaussian_filter(img: np.ndarray,
                           ksize: tuple = (5, 5),
                           sigma: float = 0) -> np.ndarray:
    """
    Gaussian Filter (pembanding):
        G(x,y) = (1 / 2*pi*sigma^2) * exp(-(x^2+y^2) / (2*sigma^2))
    """
    return cv2.GaussianBlur(img, ksize, sigma)


def apply_nlm_filter(img: np.ndarray,
                     h: float = 10,
                     template_ws: int = 7,
                     search_ws: int = 21) -> np.ndarray:
    """
    Non-Local Means (NLM) Filter (pembanding):
    Memanfaatkan redundansi patch di seluruh gambar untuk estimasi noise.
    """
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, h=h,
                                        templateWindowSize=template_ws,
                                        searchWindowSize=search_ws)
    return cv2.fastNlMeansDenoisingColored(img, h=h,
                                           templateWindowSize=template_ws,
                                           searchWindowSize=search_ws)


# =============================================================================
# FUNGSI VISUALISASI
# =============================================================================

def plot_comparison(images: list, titles: list, save_path: str,
                    suptitle: str = "", cmap: str = None) -> None:
    """Tampilkan perbandingan beberapa citra dalam satu figure."""
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if suptitle:
        fig.suptitle(suptitle, fontsize=13, fontweight='bold')
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Gambar disimpan: {save_path}")


def print_metrics_table(results: dict) -> None:
    """Cetak tabel metrik ke konsol."""
    header = f"{'Metode':<22} {'MSE':>10} {'PSNR (dB)':>12} {'SNR (dB)':>10} {'SSIM':>8}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(f"{name:<22} {m['MSE']:>10.2f} {m['PSNR']:>12.2f} {m['SNR']:>10.2f} {m['SSIM']:>8.4f}")


# =============================================================================
# PIPELINE UTAMA
# =============================================================================

def process_image1(noisy_path: str, ref_path: str, output_dir: str) -> None:
    """
    Pipeline Citra 1 (Street - Color, Gaussian + Haze):
      Noisy → Bilateral Filter → Evaluasi
    """
    print("\n" + "="*60)
    print("CITRA 1: Street (Color - Gaussian Noise + Haze)")
    print("="*60)

    noisy = load_image(noisy_path, grayscale=False)
    ref   = load_image(ref_path,   grayscale=False)
    noisy = resize_to_match(noisy, ref)

    bilateral = apply_bilateral_filter(noisy, d=9, sigma_color=75, sigma_space=75)
    gaussian  = apply_gaussian_filter(noisy, ksize=(5, 5))
    median    = apply_median_filter(noisy, ksize=5)

    methods = {
        "Noisy (Baseline)": noisy,
        "Gaussian Filter":  gaussian,
        "Median Filter":    median,
        "Bilateral Filter": bilateral,
    }
    metrics = {name: evaluate_all(img, ref, color=True) for name, img in methods.items()}

    print("\nTabel Evaluasi Citra 1:")
    print_metrics_table(metrics)

    plot_comparison(
        images=[noisy, bilateral, ref],
        titles=["Input (Noisy)", "Bilateral Filter (Output)", "Reference"],
        save_path=os.path.join(output_dir, "result_citra1.png"),
        suptitle="Citra 1: Perbaikan dengan Bilateral Filter",
    )

    out_path = os.path.join(output_dir, "citra1_bilateral.png")
    Image.fromarray(bilateral).save(out_path)
    print(f"  Citra hasil disimpan: {out_path}")


def process_image2(noisy_path: str, ref_path: str, output_dir: str) -> None:
    """
    Pipeline Citra 2 (Airplane - Grayscale, Salt & Pepper):
      Noisy → Median Filter → Evaluasi
    """
    print("\n" + "="*60)
    print("CITRA 2: Airplane (Grayscale - Salt & Pepper Noise)")
    print("="*60)

    noisy = load_image(noisy_path, grayscale=True)
    ref   = load_image(ref_path,   grayscale=True)
    noisy = resize_to_match(noisy, ref)

    median   = apply_median_filter(noisy, ksize=3)
    gaussian = apply_gaussian_filter(noisy, ksize=(5, 5))
    nlm      = apply_nlm_filter(noisy, h=10)

    methods = {
        "Noisy (Baseline)": noisy,
        "Gaussian Filter":  gaussian,
        "Median Filter":    median,
        "NLM Filter":       nlm,
    }
    metrics = {name: evaluate_all(img, ref, color=False) for name, img in methods.items()}

    print("\nTabel Evaluasi Citra 2:")
    print_metrics_table(metrics)

    # Visualisasi hasil terbaik (Median)
    plot_comparison(
        images=[noisy, median, ref],
        titles=["Input (Noisy)", "Median Filter (Output)", "Reference"],
        save_path=os.path.join(output_dir, "result_citra2.png"),
        suptitle="Citra 2: Perbaikan dengan Median Filter",
        cmap='gray',
    )

    # Simpan citra hasil
    out_path = os.path.join(output_dir, "citra2_median.png")
    Image.fromarray(median).save(out_path)
    print(f"  Citra hasil disimpan: {out_path}")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # ---- Konfigurasi Path ----
    IMG1_NOISY = "D:\\Kuliah\\SEMESTER 4\\PENGOLAHAN CITRA DIGITAL\\img1_noisy.png"   # Citra 1 noisy (street)
    IMG1_REF   = "D:\\Kuliah\\SEMESTER 4\\PENGOLAHAN CITRA DIGITAL\\img1_ref.png"     # Citra 1 referensi
    IMG2_NOISY = "D:\\Kuliah\\SEMESTER 4\\PENGOLAHAN CITRA DIGITAL\\img2_noisy.png"   # Citra 2 noisy (airplane)
    IMG2_REF   = "D:\\Kuliah\\SEMESTER 4\\PENGOLAHAN CITRA DIGITAL\\img2_ref.png"     # Citra 2 referensi
    OUTPUT_DIR = "D:\\Kuliah\\SEMESTER 4\\PENGOLAHAN CITRA DIGITAL\\OUTPUT"   # folder output untuk menyimpan hasil

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    process_image1(IMG1_NOISY, IMG1_REF, OUTPUT_DIR)
    process_image2(IMG2_NOISY, IMG2_REF, OUTPUT_DIR)

    print("\n✓ Proses selesai. Cek folder:", OUTPUT_DIR)
