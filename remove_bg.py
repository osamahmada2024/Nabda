from PIL import Image

def remove_white_bg(image_path, output_path, threshold=240):
    img = Image.open(image_path)
    img = img.convert("RGBA")
    datas = img.getdata()

    newData = []
    for item in datas:
        # Check if the pixel is near-white
        if item[0] > threshold and item[1] > threshold and item[2] > threshold:
            # Change near-white pixels to transparent
            newData.append((255, 255, 255, 0))
        else:
            newData.append(item)

    img.putdata(newData)
    img.save(output_path, "PNG")

if __name__ == "__main__":
    remove_white_bg("src/views/static/human_heart.png", "src/views/static/human_heart_transparent.png", threshold=235)
