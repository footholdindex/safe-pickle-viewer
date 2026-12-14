# Safe Pickle Viewer for VS Code

Look inside a Python pickle (.pkl, .pickle) without running it: a readable tree, with NumPy arrays and pandas DataFrames as tables, and a list of every module the file would import and every command it would run if loaded in Python. Needs no Python.

[Install from the Visual Studio Marketplace](https://marketplace.visualstudio.com/items?itemName=footholdindex.safe-pickle-viewer) · [Home page](https://footholdindex.com/tools/safe-pickle-viewer/) · [Report a problem](https://github.com/footholdindex/safe-pickle-viewer/issues)

![A pandas DataFrame from a pickle shown as a table with its column names](https://footholdindex.com/assets/tools/safe-pickle-viewer/dataframe.png)

![A pickle that would run a shell command when loaded, flagged at the top](https://footholdindex.com/assets/tools/safe-pickle-viewer/danger.png)

## Why

Loading a pickle in Python can run any code the file names: that is how pickle works. Many pickle viewers load the file with Python, which runs that code, or show the raw opcode listing from `pickletools`, which is hard to read. This viewer reads the opcodes itself, in JavaScript, and builds the structure without calling anything. Nothing named in the file is imported or executed.

## What it shows

- The structure as a tree: dicts, lists, tuples, sets, strings, numbers, bytes, and objects with their class name and stored attributes.
- NumPy arrays as tables, with statistics and a heatmap, read straight from the bytes in the file.
- pandas DataFrames as tables with column names and the index as row labels, each column also on its own with statistics, and Series as columns.
- A safety panel: every module and name the file would import when loaded in Python, each marked as one that runs commands or code, a common data type, or not on our list; and every call that would run a command, with its arguments (for example `os.system('…')`).

## What it opens

- Pickle protocols 0 to 5. Protocol 5 out-of-band buffers live outside the file, so they are listed as not readable.
- NumPy arrays, and pandas DataFrames and Series as pandas 2 writes them.
- `.pkl` files that are text, such as Apple's Pkl configuration language, open in the normal text editor instead.

## What it does not do

- It does not run, import or unpickle anything. Objects of your own classes are shown as their class name and stored state, not rebuilt.
- No editing. Files are never written.
- No PyTorch `.pt`/`.pth` zip archives and no joblib arrays yet. Files with data after the pickle show the pickle part with a note.
- Pickles of more than 5 million opcodes are refused with an error rather than shown in part.
- The danger list is not complete. A name marked "not on our list" may also run code when the file is loaded; only open such files in Python if you trust where they came from.
- No network access and no telemetry.

## Large files

Byte strings and arrays larger than 4 KB are not read while parsing; the viewer records where they are and reads only the cells on screen. A pickle holding a large array opens at once: in the tests, a 30 MB array pickle is opened with under 2 MB of reads.

## Privacy

Everything runs locally. The extension makes no network requests and collects no data. The webview uses a strict Content-Security-Policy and loads no remote resources.

## Also from Foothold Index

- [NumPy Array Viewer](https://footholdindex.com/tools/numpy-array-viewer/?utm_source=vscode-pickle-viewer): `.npy` and `.npz` arrays as a table, with statistics, a heatmap, images and plots, reading only the bytes on screen.
- [Spreadsheet Viewer](https://footholdindex.com/tools/spreadsheet-viewer/?utm_source=vscode-pickle-viewer): Excel, OpenDocument and large CSV files as a read-only table, with find, sort and column statistics.

## Who makes this

[Foothold Index](https://footholdindex.com/?utm_source=vscode-pickle-viewer), a project that measures how new plugins and extensions fare in their marketplaces. The JavaScript ships unminified inside the extension, so you can read what it does.

Home page: [footholdindex.com/tools/safe-pickle-viewer](https://footholdindex.com/tools/safe-pickle-viewer/?utm_source=vscode-pickle-viewer)

Problems and requests: hello@footholdindex.com
