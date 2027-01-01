# 示例图片

- `cyclist.jpg` 来自 Clem Onojeghuo 拍摄的 [Man riding bicycle (Unsplash)](https://commons.wikimedia.org/wiki/File:Man_riding_bicycle_(Unsplash).jpg)，使用 Wikimedia Commons 提供的 960 像素版本，CC0。网站和离线网页使用由同一张照片转换而来的 `cyclist.webp`，同为 CC0。
- `cat.png` 来自 Stefan van der Walt 拍摄的 [Chelsea](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)，取自 [scikit-image v0.22.0](https://github.com/scikit-image/scikit-image/blob/v0.22.0/skimage/data/chelsea.png)，CC0。
- `../reports/cyclist.jpg` 是第一张照片经本项目原生程序加框后的输出。示例照片用于演示与功能测试，精度评测使用另外列出的完整数据集。

以下命令从项目根目录重新编码演示图。编码器版本可能影响输出字节。

```sh
ffmpeg -i examples/cyclist.jpg -c:v libwebp -quality 66 -compression_level 6 -frames:v 1 cyclist.webp
```

## 线上样例图库

以下 16 张照片来自 Wikimedia Commons，均为 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。点样例名可在演示页运行检测或分割。每张图均由浏览器现场推理。选择这些场景是为了展示不同物体、远景与遮挡，样例中的效果不能代表测试集平均精度。

| 在线样例 | 摄影 | 照片来源 |
| --- | --- | --- |
| [骑行者](https://www.soar-lab.org/swiftbox/?sample=cyclist) | Clem Onojeghuo | [Man riding bicycle (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Man_riding_bicycle_%28Unsplash%29.jpg) |
| [虎斑猫](https://www.soar-lab.org/swiftbox/?sample=tabby) | Sarah Dorweiler | [Tabby cat on a chair (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Tabby_cat_on_a_chair_%28Unsplash%29.jpg) |
| [老爷车](https://www.soar-lab.org/swiftbox/?sample=car) | John-Mark Kuznietsov | [Yellow vintage car (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Yellow_vintage_car_%28Unsplash%29.jpg) |
| [羊群](https://www.soar-lab.org/swiftbox/?sample=sheep) | Ariana Prestes | [Sheep in field (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Sheep_in_field_%28Unsplash%29.jpg) |
| [飞机](https://www.soar-lab.org/swiftbox/?sample=plane) | Rob Schreckhise | [Old propeller plane midair (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Old_propeller_plane_midair_%28Unsplash%29.jpg) |
| [翠鸟](https://www.soar-lab.org/swiftbox/?sample=bird) | Vincent van Zalinge | [Perched blue and orange bird (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Perched_blue_and_orange_bird_%28Unsplash%29.jpg) |
| [摩托车](https://www.soar-lab.org/swiftbox/?sample=motorbike) | Simson Petrol | [Yellow motorcycle parked (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Yellow_motorcycle_parked_%28Unsplash%29.jpg) |
| [草地小狗](https://www.soar-lab.org/swiftbox/?sample=dog) | Rodion Kutsaev | [Earnest dog in the grass (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Earnest_dog_in_the_grass_%28Unsplash%29.jpg) |
| [旧车厢](https://www.soar-lab.org/swiftbox/?sample=train) | Ryan Hafey | [Derelict train carriage (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Derelict_train_carriage_%28Unsplash%29.jpg) |
| [小马](https://www.soar-lab.org/swiftbox/?sample=horse) | Henry Chuy | [Horse (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Horse_%28Unsplash%29.jpg) |
| [站台](https://www.soar-lab.org/swiftbox/?sample=station) | Mike Kotsch | [Your train is arriving (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Your_train_is_arriving_%28Unsplash%29.jpg) |
| [窗边绿植](https://www.soar-lab.org/swiftbox/?sample=plants) | Brina Blum | [Green living room corner (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Green_living_room_corner_%28Unsplash%29.jpg) |
| [湖上小船](https://www.soar-lab.org/swiftbox/?sample=boat) | Alex Lesik | [Lonely boat (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Lonely_boat_%28Unsplash%29.jpg) |
| [牧场](https://www.soar-lab.org/swiftbox/?sample=cow) | mike anderson | [Cow In The Pasture (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Cow_In_The_Pasture_%28Unsplash%29.jpg) |
| [蓝眼猫](https://www.soar-lab.org/swiftbox/?sample=blue-eyes) | Mikhail Vasilyev | [Startled blue-eyed cat (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Startled_blue-eyed_cat_%28Unsplash%29.jpg) |
| [老电视](https://www.soar-lab.org/swiftbox/?sample=tv) | Adam Birkett | [Old television on bus (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Old_television_on_bus_%28Unsplash%29.jpg) |

[照片清单](gallery/photos.json)中的第一张复用原来的骑行者。其余 15 张按需读取 [gallery](gallery) 中同名的 WebP，长边为 960 像素。首屏的预览图使用一张 4 × 4 的缩略图，按清单顺序从左到右排列。以下命令从仓库根目录重建缩略图，需安装 FFmpeg 与 jq。

```sh
work=$(mktemp -d)
i=0
for key in $(jq -r '.[].id' examples/gallery/photos.json); do
    src=examples/gallery/$key.webp
    if [ "$key" = cyclist ]; then src=examples/cyclist.webp; fi
    ffmpeg -loglevel error -i "$src" -vf 'scale=128:80:force_original_aspect_ratio=increase,crop=128:80' -frames:v 1 "$work/$(printf 'th%02d.png' "$i")"
    i=$((i + 1))
done
ffmpeg -loglevel error -y -i "$work/th%02d.png" -vf tile=4x4 -c:v libwebp -quality 57 -compression_level 6 -frames:v 1 examples/gallery/thumbs.webp
rm "$work"/th*.png
rmdir "$work"
```
