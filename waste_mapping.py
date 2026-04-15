waste_group = {
    "Hữu cơ": ["Trái Cây", "Vỏ Trái Cây", "Vụn Bánh Mì"],
    "Vô cơ":  ["Chai Nước", "Giấy", "Hộp", "Lon"],
    "Rác còn lại": ["Pin", "Bật Lửa", "Keo", "Viết"]
}

waste_mapping = {}
for group, items in waste_group.items():
    for item in items:
        waste_mapping[item] = group

bin_suggestions = {
    "Hữu cơ": {"color": (0, 255, 0), "icon": "leaf"},
    "Vô cơ":  {"color": (0, 0, 255), "icon": "recycle"},
    "Rác còn lại": {"color": (0, 255, 255), "icon": "warning"}
}

def get_waste_info(class_name):
    group = waste_mapping.get(class_name)
    if group and group in bin_suggestions:
        info = bin_suggestions[group].copy()
        info["group"] = group
        return info
    return {
        "group": "Không xác định",
        "color": (128, 128, 128),
        "icon": "help"
    }