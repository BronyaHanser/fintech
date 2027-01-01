"""用 Tkinter 浏览 test.py 所在目录的文件结构。"""

import os
import stat
import tkinter as tk
from pathlib import Path
from tkinter import ttk


class DirectoryBrowser(ttk.Frame):
    """显示目录树，并在展开节点时读取该目录的内容。"""

    def __init__(self, window, root_path):
        super().__init__(window, padding=20)
        self.pack(fill="both", expand=True)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        ttk.Label(self, text="工作区目录", font=("Microsoft YaHei UI", 16, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(self, text=str(root_path)).grid(
            row=1, column=0, sticky="w", pady=(4, 14)
        )

        self.tree = ttk.Treeview(self, columns=("kind",), selectmode="browse")
        self.tree.heading("#0", text="名称", anchor="w")
        self.tree.heading("kind", text="类型", anchor="w")
        self.tree.column("#0", width=580, minwidth=240)
        self.tree.column("kind", width=110, stretch=False)
        self.tree.grid(row=2, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        scrollbar.grid(row=2, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)

        # 仅保存尚未读取的目录。占位子节点让 Tkinter 显示展开箭头。
        self.pending_paths = {}
        self.tree.bind("<<TreeviewOpen>>", self.open_directory)
        root_node = self.tree.insert("", "end", text=root_path.name, values=("目录",), open=True)
        self.load_directory(root_node, root_path)
        self.tree.focus(root_node)
        self.tree.selection_set(root_node)

    def open_directory(self, _event):
        """展开节点时，用实际内容替换占位子节点。"""
        node = self.tree.focus()
        path = self.pending_paths.pop(node, None)
        if path is not None:
            self.tree.delete(*self.tree.get_children(node))
            self.load_directory(node, path)

    def load_directory(self, node, path):
        """读取一层目录，按目录优先、同类按名称排序。"""
        try:
            with os.scandir(path) as entries:
                items = [(entry.name, self.entry_kind(entry)) for entry in entries]
        except OSError as error:
            self.tree.insert(node, "end", text=f"无法读取目录：{error.strerror}")
            return

        if not items:
            self.tree.insert(node, "end", text="（空目录）")
            return

        items.sort(key=lambda item: (item[1] != "目录", item[0].casefold(), item[0]))
        for name, kind in items:
            child = self.tree.insert(node, "end", text=name, values=(kind,))
            if kind == "目录":
                self.pending_paths[child] = path / name
                self.tree.insert(child, "end", text="正在等待展开")

    @staticmethod
    def entry_kind(entry):
        """标记链接和 Windows 联接点，避免沿链接循环浏览。"""
        try:
            if entry.is_symlink():
                return "链接"
            if entry.is_dir(follow_symlinks=False):
                if os.name == "nt":
                    attributes = entry.stat(follow_symlinks=False).st_file_attributes
                    if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                        return "链接"
                return "目录"
        except OSError:
            return "无法读取"
        return "文件"


def main():
    # 以脚本位置为根目录，从 VS Code 或其他目录启动时结果一致。
    root_path = Path(__file__).resolve().parent
    window = tk.Tk()
    window.title("工作区目录结构")
    window.geometry("780x530")
    window.minsize(480, 320)
    DirectoryBrowser(window, root_path)
    window.mainloop()


if __name__ == "__main__":
    main()
