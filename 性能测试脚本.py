# performance_test.py
import time
import torch
import cv2 as cv
import numpy as np
from PIL import Image
from MobileNetV3 import MobileNetV3
from torchvision.transforms import Compose, Resize, ToTensor, Normalize


def test_performance():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"测试设备: {device}")
    if device.type == 'cuda':
        print(f"GPU型号: {torch.cuda.get_device_name()}")

    # 加载模型
    model = MobileNetV3()
    try:
        model.load_state_dict(torch.load('./weights/MobileNetV3.pth',
                                         map_location=device, weights_only=True))
        print("✅ 模型加载成功")
    except:
        print("❌ 未找到模型")
        return

    model.to(device)
    model.eval()

    # 数据预处理
    transform = Compose([
        Resize((550, 550)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 测试1: 纯模型推理性能（不含图像处理）
    print("\n" + "=" * 60)
    print("测试1: 纯模型推理性能")
    print("=" * 60)

    # 预热
    print("🔥 预热模型...")
    dummy_input = torch.randn(1, 3, 550, 550).to(device)
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy_input)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    # 基准测试
    num_tests = 100
    inference_times = []

    print(f"🔄 进行 {num_tests} 次推理测试...")

    for i in range(num_tests):
        dummy_input = torch.randn(1, 3, 550, 550).to(device)

        start_time = time.perf_counter()

        with torch.no_grad():
            output = model(dummy_input)

        if device.type == 'cuda':
            torch.cuda.synchronize()

        end_time = time.perf_counter()
        inference_time = (end_time - start_time) * 1000  # 转毫秒
        inference_times.append(inference_time)

    # 统计结果
    inference_times = np.array(inference_times)

    print(f"📊 纯推理性能报告:")
    print(f"   平均推理时间: {inference_times.mean():.2f} ms")
    print(f"   最小推理时间: {inference_times.min():.2f} ms")
    print(f"   最大推理时间: {inference_times.max():.2f} ms")
    print(f"   标准差: {inference_times.std():.2f} ms")
    print(f"   预估最大FPS: {1000 / inference_times.mean():.1f}")

    # 测试2: 完整流水线性能（包含图像处理）
    print("\n" + "=" * 60)
    print("测试2: 完整流水线性能（模拟真实场景）")
    print("=" * 60)

    # 创建模拟的ROI图像
    def create_test_image():
        # 创建一个550x550的随机彩色图像模拟ROI
        random_img = np.random.randint(0, 255, (550, 550, 3), dtype=np.uint8)
        return random_img

    pipeline_times = []

    print(f"🔄 进行 {num_tests} 次完整流水线测试...")

    for i in range(num_tests):
        test_img = create_test_image()
        pil_img = Image.fromarray(test_img)

        start_time = time.perf_counter()

        # 完整处理流程
        torsor_frame = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(torsor_frame)
            output = output.softmax(-1)

        if device.type == 'cuda':
            torch.cuda.synchronize()

        end_time = time.perf_counter()
        pipeline_time = (end_time - start_time) * 1000
        pipeline_times.append(pipeline_time)

    pipeline_times = np.array(pipeline_times)

    print(f"📊 完整流水线性能报告:")
    print(f"   平均处理时间: {pipeline_times.mean():.2f} ms")
    print(f"   预估实际FPS: {1000 / pipeline_times.mean():.1f}")

    # 测试3: 实时摄像头性能测试
    print("\n" + "=" * 60)
    print("测试3: 实时摄像头性能测试")
    print("=" * 60)

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 摄像头无法打开，跳过实时测试")
        return

    # 性能统计
    frame_count = 0
    total_inference_time = 0
    total_pipeline_time = 0
    test_duration = 10  # 测试10秒

    print(f"🎥 开始 {test_duration} 秒实时性能测试...")
    print("按 'q' 键提前结束测试")

    start_test_time = time.time()

    while (time.time() - start_test_time) < test_duration:
        frame_start_time = time.perf_counter()

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv.flip(frame, 1)

        # 模拟ROI提取
        x, y, w, h = 100, 100, 550, 550
        roi = frame[y:y + h, x:x + w]

        if roi.shape[0] > 0 and roi.shape[1] > 0:
            roi_resized = cv.resize(roi, (550, 550))
            roi_rgb = cv.cvtColor(roi_resized, cv.COLOR_BGR2RGB)
            pil_img = Image.fromarray(roi_rgb)

            # 推理计时开始
            inference_start = time.perf_counter()

            torsor_frame = transform(pil_img).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(torsor_frame)
                output = output.softmax(-1)

            if device.type == 'cuda':
                torch.cuda.synchronize()

            inference_time = (time.perf_counter() - inference_start) * 1000
            total_inference_time += inference_time

            # 模拟结果显示
            conf_value, max_idx = output.max(dim=1)

        # 完整帧处理时间
        frame_time = (time.perf_counter() - frame_start_time) * 1000
        total_pipeline_time += frame_time
        frame_count += 1

        # 显示实时性能信息
        current_fps = 1000 / frame_time if frame_time > 0 else 0
        cv.putText(frame, f'FPS: {current_fps:.1f}', (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv.putText(frame, f'Frame: {frame_count}', (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv.imshow('Performance Test - Press Q to exit', frame)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()

    # 最终性能报告
    if frame_count > 0:
        avg_inference_time = total_inference_time / frame_count
        avg_pipeline_time = total_pipeline_time / frame_count
        avg_fps = 1000 / avg_pipeline_time

        print("\n" + "=" * 60)
        print("🎯 最终性能总结报告")
        print("=" * 60)
        print(f"📈 性能指标:")
        print(f"   总处理帧数: {frame_count}")
        print(f"   平均推理时间: {avg_inference_time:.2f} ms")
        print(f"   平均帧处理时间: {avg_pipeline_time:.2f} ms")
        print(f"   平均帧率(FPS): {avg_fps:.1f}")
        print(f"   图像处理开销: {avg_pipeline_time - avg_inference_time:.2f} ms")

        print(f"⚡ 性能评级:")
        if avg_fps >= 30:
            print("   🟢 优秀 - 完全流畅的实时性能")
        elif avg_fps >= 20:
            print("   🟡 良好 - 可接受的实时性能")
        elif avg_fps >= 10:
            print("   🟠 一般 - 基本实时，略有卡顿")
        else:
            print("   🔴 较差 - 需要优化")

        print(f"💡 优化建议:")
        if avg_inference_time > 50:
            print("   - 考虑减小模型输入尺寸")
            print("   - 尝试使用更轻量级的模型")
        if (avg_pipeline_time - avg_inference_time) > 20:
            print("   - 图像预处理开销较大，可优化")
        if avg_fps < 15:
            print("   - 建议使用GPU加速")
            print("   - 考虑使用半精度推理")


if __name__ == "__main__":
    test_performance()