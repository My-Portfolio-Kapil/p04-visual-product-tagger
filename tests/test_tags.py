import pandas as pd

from app import tags


def test_rows_with_commas_in_the_name_are_repaired(tmp_path):
    csv = tmp_path / "styles.csv"
    csv.write_text("id,gender,masterCategory,subCategory,articleType,baseColour,season,year,usage,productDisplayName\n"
                   "1,Men,Apparel,Topwear,Shirts,Blue,Summer,2012,Casual,Plain Shirt\n"
                   "2,Women,Footwear,Shoes,Heels,Red,Fall,2011,Party,Heels, Red, Size 5\n")
    df = tags.load_styles(csv)
    assert len(df) == 2
    assert df.loc[1, "productDisplayName"] == "Heels, Red, Size 5"
    assert df.loc[1, "usage"] == "Party"


def test_every_colour_in_the_dataset_has_a_group():
    colours = ['Beige', 'Black', 'Blue', 'Bronze', 'Brown', 'Burgundy', 'Charcoal', 'Coffee Brown', 'Copper',
               'Cream', 'Fluorescent Green', 'Gold', 'Green', 'Grey', 'Grey Melange', 'Khaki', 'Lavender',
               'Lime Green', 'Magenta', 'Maroon', 'Mauve', 'Metallic', 'Multi', 'Mushroom Brown', 'Mustard',
               'Navy Blue', 'Nude', 'Off White', 'Olive', 'Orange', 'Peach', 'Pink', 'Purple', 'Red', 'Rose',
               'Rust', 'Sea Green', 'Silver', 'Skin', 'Steel', 'Tan', 'Taupe', 'Teal', 'Turquoise Blue', 'White',
               'Yellow']
    assert set(colours) == set(tags.COLOUR_TO_GROUP)
    assert tags.colour_group("Navy Blue") == "Blue"


def test_rare_article_types_become_other(monkeypatch, tmp_path):
    for i in range(3):
        (tmp_path / f"{i}.jpg").touch()
    monkeypatch.setattr(tags, "IMAGES", tmp_path)
    monkeypatch.setattr(tags, "MIN_ARTICLE_IMAGES", 2)
    df = pd.DataFrame({"id": [0, 1, 2, 3], "articleType": ["Shirts", "Shirts", "Ties", "Shirts"],
                       **{t: "x" for t in ["masterCategory", "subCategory", "baseColour", "gender", "usage",
                                           "season", "productDisplayName"]}})
    out = tags.prepare(df)
    assert list(out["id"]) == [0, 1, 2]          # id 3 has no image
    assert list(out["articleType"]) == ["Shirts", "Shirts", "Other"]
