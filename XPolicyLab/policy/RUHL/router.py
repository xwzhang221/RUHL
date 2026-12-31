"""Instruction-only routing. Observation-first games must not clear the arms."""

from .articulation import (
    fill_egg_holder,
    press_by_number,
    store_laptop_and_headphones,
    swap_blocks,
)
from .desk_sort import classify_objects, make_kong, organize_table
from .dynamic_mem import imitate_sorting_sequence, match_and_pick_from_conveyor
from .mugs_sweep import hang_mugs, sweep_blocks
from .plug_key import insert_key, plug_in_charger
from .toast import make_toast


def _skill(text):
    if "button" in text and "number" in text and "press" in text:
        return press_by_number
    if "block" in text and "mat" in text and "button" in text:
        return swap_blocks
    if "egg" in text and "holder" in text:
        return fill_egg_holder
    if "headphone" in text and "laptop" in text:
        return store_laptop_and_headphones
    if "toaster" in text and ("bread" in text or "slice" in text):
        return make_toast
    if "conveyor" in text and "first" in text and "image" not in text:
        return match_and_pick_from_conveyor
    if "discard" in text or "kong" in text:
        return make_kong
    if (
        "order" in text
        and "basket" in text
        and ("observe" in text or "same order" in text)
    ):
        return imitate_sorting_sequence
    if (
        "baskets" in text
        and ("categor" in text or "classif" in text)
        and "left basket" not in text
    ):
        return classify_objects
    if "keyboard" in text and ("clock" in text or "figurine" in text):
        return organize_table
    if "mug" in text and "hang" in text:
        return hang_mugs
    if "dustpan" in text or ("sweep" in text and "block" in text):
        return sweep_blocks
    if "charger" in text and ("strip" in text or "plug" in text):
        return plug_in_charger
    if "keyhole" in text or ("key" in text and "lock" in text):
        return insert_key


def clear_needed(text):
    return _skill(text) in (
        press_by_number,
        swap_blocks,
        fill_egg_holder,
        store_laptop_and_headphones,
        make_toast,
        hang_mugs,
        sweep_blocks,
        plug_in_charger,
        insert_key,
        organize_table,
        classify_objects,
    )


def dispatch(agent, text, c):
    skill = _skill(text)
    if skill:
        return skill(agent, c)
