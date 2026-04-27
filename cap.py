import cv2
import numpy as np

def get_dark_channel(image, size=15):
    min_channel = np.amin(image, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    dark_channel = cv2.erode(min_channel, kernel)
    return dark_channel

def estimate_transmission(image, omega=0.95, size=15):
    dark_channel = get_dark_channel(image, size)
    transmission = 1 - omega * dark_channel
    return transmission

def estimate_atmospheric_light(image, dark_channel, top_percent=0.1):
    h, w = dark_channel.shape
    num_pixels = int(h * w * top_percent)
    dark_vec = dark_channel.reshape(h * w)
    image_vec = image.reshape(h * w, 3)
    indices = dark_vec.argsort()[::-1][:num_pixels]
    atmospheric_light = np.mean(image_vec[indices], axis=0)
    return atmospheric_light

def recover_image(image, transmission, atmospheric_light, t0=0.1):
    transmission = np.maximum(transmission, t0)
    J = (image - atmospheric_light) / transmission[:, :, np.newaxis] + atmospheric_light
    J = np.clip(J, 0, 1)
    return J

def dehaze(image):
    image = image.astype('float64') / 255
    transmission = estimate_transmission(image)
    dark_channel = get_dark_channel(image)
    atmospheric_light = estimate_atmospheric_light(image, dark_channel)
    dehazed_image = recover_image(image, transmission, atmospheric_light)
    return (dehazed_image * 255).astype('uint8')


def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("Error: Unable to open the input video.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        print(f"Processing frame {frame_count}")
        dehazed_frame = dehaze(frame)

        out.write(dehazed_frame)

        # Optional: show progress
        cv2.imshow('Dehazed Frame', dehazed_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Dehazing completed!")


if __name__ == '__main__':
    process_video(r"/Users/rithvik/Downloads/Barracuda.mp4", "dehazed_video.mp4")
