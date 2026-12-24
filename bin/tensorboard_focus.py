#!/usr/bin/env python3
import os
import sys
import argparse
import curses
from pathlib import Path

def manage_focus(stdscr, focus_dir_name, base_dir):
    curses.curs_set(0)
    curses.init_pair(1, curses.COLOR_BLACK, curses.COLOR_WHITE)
    curses.init_pair(2, curses.COLOR_RED, curses.COLOR_BLACK) # For the Purge hint
    
    base_dir = Path(base_dir).expanduser().absolute()
    if not base_dir.is_dir():
        raise SystemExit(f"tensorboard dir not found: {base_dir}")
    focus_dir = base_dir / focus_dir_name
    focus_dir.mkdir(parents=True, exist_ok=True)

    current_row = 0
    scroll_top = 0
    search_query = ""

    while True:
        # 1. Get directories and filter
        all_subdirs = sorted([d.name for d in base_dir.iterdir() if d.is_dir() and d != focus_dir])
        filtered_subdirs = [d for d in all_subdirs if search_query.lower() in d.lower()]
        
        # Identify current symlinks
        marked = {os.path.basename(os.readlink(l)) for l in focus_dir.iterdir() if l.is_symlink() and l.exists()}

        height, width = stdscr.getmaxyx()
        header_height = 5 # Adjusted for extra help line
        page_size = height - header_height - 1
        
        if current_row >= len(filtered_subdirs):
            current_row = max(0, len(filtered_subdirs) - 1)

        stdscr.clear()
        stdscr.addstr(0, 0, f"FOCUS MANAGER | {len(marked)} links", curses.A_BOLD)
        stdscr.addstr(1, 0, "Arrows: Nav | Space: Toggle | PgUp/Dn/Home/End: Jump | Q: Quit", curses.A_DIM)
        
        # Added Purge Hint
        stdscr.addstr(2, 0, "SHIFT+X: Purge All Symlinks", curses.color_pair(2))

        search_label = f"SEARCH: {search_query}_" if search_query else "SEARCH: (type to filter...)"
        stdscr.addstr(3, 0, search_label, curses.color_pair(1) if search_query else curses.A_NORMAL)

        # Draw List
        visible_slice = filtered_subdirs[scroll_top : scroll_top + page_size]
        for i, name in enumerate(visible_slice):
            idx = i + scroll_top
            is_marked = "*" if name in marked else " "
            label = f" [{is_marked}] {name} ".ljust(width - 1)
            
            if idx == current_row:
                stdscr.attron(curses.color_pair(1))
                stdscr.addstr(i + header_height, 0, label)
                stdscr.attroff(curses.color_pair(1))
            else:
                stdscr.addstr(i + header_height, 0, label)

        stdscr.refresh()
        key = stdscr.getch()

        # Core Logic
        if key == 27:
            break
        
        # --- PURGE LOGIC ---
        elif key == ord('X'):
            for l in focus_dir.iterdir():
                if l.is_symlink():
                    l.unlink()
        
        # Navigation
        elif key == curses.KEY_UP:
            current_row = max(0, current_row - 1)
        elif key == curses.KEY_DOWN:
            current_row = min(len(filtered_subdirs) - 1, current_row + 1)
        elif key == curses.KEY_PPAGE:
            current_row = max(0, current_row - page_size)
        elif key == curses.KEY_NPAGE:
            current_row = min(len(filtered_subdirs) - 1, current_row + page_size)
        elif key == curses.KEY_HOME:
            current_row = 0
        elif key == curses.KEY_END:
            current_row = len(filtered_subdirs) - 1
            
        # Toggle Symlink
        elif key == ord(' '):
            if filtered_subdirs:
                name = filtered_subdirs[current_row]
                link_path = focus_dir / name
                if name in marked:
                    link_path.unlink()
                else:
                    link_path.symlink_to(Path("..") / name)
        
        # Search & Filtering
        elif key in (10,):  # ENTER
            search_query = ""
            current_row = 0
        elif key in (curses.KEY_BACKSPACE, 127, 8):
            search_query = search_query[:-1]
            current_row = 0
        elif 32 <= key <= 126:
            search_query += chr(key)
            current_row = 0

        # Scroll adjustment
        if current_row < scroll_top:
            scroll_top = current_row
        elif current_row >= scroll_top + page_size:
            scroll_top = max(0, current_row - page_size + 1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Manage TensorBoard focus symlink directory."
    )
    parser.add_argument(
        "focus_dir",
        nargs="?",
        default="focus",
        help="focus directory name inside the TensorBoard dir (default: focus)",
    )
    parser.add_argument(
        "--tensorboard-dir",
        default=os.path.join(os.path.expanduser("~"), "tensorboard"),
        help="TensorBoard root dir (default: $HOME/tensorboard)",
    )
    args = parser.parse_args()
    focus_dir_name = os.path.basename(os.path.normpath(args.focus_dir))
    curses.wrapper(
        manage_focus, focus_dir_name=focus_dir_name, base_dir=args.tensorboard_dir
    )
