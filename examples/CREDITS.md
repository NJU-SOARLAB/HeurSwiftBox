# 示例图片

- `cyclist.jpg` 来自 Clem Onojeghuo 拍摄的 [Man riding bicycle (Unsplash)](https://commons.wikimedia.org/wiki/File:Man_riding_bicycle_(Unsplash).jpg)，使用 Wikimedia Commons 提供的 960 像素版本，CC0。网站和离线网页使用由同一张照片转换而来的 `cyclist.webp`，同为 CC0。
- `cat.png` 来自 Stefan van der Walt 拍摄的 [Chelsea](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)，取自 [scikit-image v0.22.0](https://github.com/scikit-image/scikit-image/blob/v0.22.0/skimage/data/chelsea.png)，CC0。
- `../reports/cyclist.jpg` 是第一张照片经本项目原生程序加框后的输出。示例照片用于演示与功能测试，精度评测使用另外列出的完整数据集。

以下命令从项目根目录重新编码演示图。编码器版本可能影响输出字节。

```sh
ffmpeg -i examples/cyclist.jpg -c:v libwebp -quality 66 -compression_level 6 -frames:v 1 cyclist.webp
```
