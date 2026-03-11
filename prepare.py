import os
import shutil

class_dresden = {
    0: "abdominal_wall",
    1: "colon",
    2: "liver",
    3: "pancreas",
    4: "small_intestine",
    5: "spleen",
    6: "stomach",
    7: "ureter",
    8: "vesicular_glands",
    9: "inferior_mesenteric_artery",
    10: "intestinal_veins",
}

target_cls = [0, 1, 2, 3, 4, 5, 6]
sample_list = open(f"datasets/data/dresden/test.txt", "r").read().splitlines()

data_root = "/path/to/Dresden"
target_folder = "/path/to/Dresden/train_gan/valid/first_stage_images"

for cls in target_cls:
    for sample in sample_list:
        if os.path.exists(os.path.join(data_root, class_dresden[cls], sample)):
            for name in os.listdir(os.path.join(data_root, class_dresden[cls], sample)):
                if name.startswith("image"):
                    new_name = f"{sample}_{name}"
                    shutil.copy(os.path.join(data_root, class_dresden[cls], sample, name), os.path.join(target_folder, class_dresden[cls] + '_' + new_name))
