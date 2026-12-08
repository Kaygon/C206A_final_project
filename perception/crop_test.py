from PIL import Image

image = Image.open("test_images/arm_b_port.png")

w, h = image.size

roi = (
    int(0.4 * w),
    int(0.2 * h),
    int(0.7 * w),
    int(0.6 * h)
)

cropped = image.crop(roi)

cropped.save("test_images/arm_b_cropped.png")

print("Original:", image.size)
print("Cropped:", cropped.size)
print("ROI:", roi)
