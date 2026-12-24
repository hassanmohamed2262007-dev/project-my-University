"""Hotel Booking Cancellation - Professional GUI (Tkinter)
Run:  python app_short.py      (keep hotel_bookings_raw.csv in the same folder)

ترتيب الملف:
  0) المكتبات      1) الإعدادات      2) Pandas: تنظيف البيانات
  3) Scikit-learn: التجهيز والتدريب      4) Matplotlib: الرسومات
  5) Tkinter: الواجهة      6) تشغيل البرنامج
"""



# region 0) المكتبات
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter import font as tkfont
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')  # لازم قبل استدعاء الـ backend
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# endregion

# region 1) الإعدادات
SIDE_BG, SIDE_HOVER = '#0f172a', '#1e293b'          # sidebar
BG, CARD, BORDER = '#f1f5f9', '#ffffff', '#e2e8f0'  # content area
TEXT, MUTED = '#0f172a', '#64748b'
BLUE, ORANGE = '#2563eb', '#f97316'
GREEN, RED, PURPLE = '#16a34a', '#dc2626', '#7c3aed'
FONT = 'Segoe UI'  # replaced at runtime by the best available font
DEFAULT_FILE = Path(__file__).with_name('hotel_bookings_raw.csv')
LEAK = ['reservation_status', 'reservation_status_date', 'assigned_room_type', 'required_car_parking_spaces']

# endregion

# region 2) Pandas: تنظيف البيانات
def clean_data(raw):
    df = raw.drop_duplicates()
    df = df.drop(columns='company')
    df['agent'] = df['agent'].fillna(0).astype(int)
    df['children'] = df['children'].fillna(df['children'].median()).astype(int)
    df['country'] = df['country'].fillna('Unknown')
    df['meal'] = df['meal'].replace('Undefined', 'SC')
    df = df[df[['adults', 'children', 'babies']].sum(axis=1) > 0]
    df = df[(df['adr'] >= 0) & (df['adr'] <= 1000)]
    return df.drop_duplicates().reset_index(drop=True)

# endregion

# region 3) Scikit-learn + NumPy: تجهيز البيانات وتدريب موديل KNN
# region 3-أ) المعالجة المسبقة
def preprocess(df):
    X = df.drop(columns=LEAK + ['is_canceled']).copy()
    X['agent'] = X['agent'].astype(str)
    y = df['is_canceled']
    num = X.select_dtypes(include='number').columns.tolist()
    cat = [c for c in X.columns if c not in num]
    split = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    prep = ColumnTransformer([('num', StandardScaler(), num),
        ('cat', OneHotEncoder(max_categories=11, handle_unknown='infrequent_if_exist', sparse_output=False), cat),])
    return split, prep, num, cat
# endregion

# region 3-ب) تدريب الموديل
def train_model(split, prep, progress):
    X_train, X_test, y_train, y_test = split
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
    A, B = prep.fit_transform(X_tr), prep.transform(X_val)
    ks, scores = [5, 9, 15, 21, 31, 41], []
    for k in ks:
        progress(f'Trying K = {k} ...')
        scores.append(KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(A, y_tr).score(B, y_val))
    best_k = ks[int(np.argmax(scores))]
    progress(f'Training final model (K = {best_k}) ...')
    model = Pipeline([('prep', prep), ('knn', KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1))]).fit(X_train, y_train)
    pred = model.predict(X_test)
    return dict(model=model, ks=ks, scores=scores, best_k=best_k,
                acc=accuracy_score(y_test, pred), prec=precision_score(y_test, pred),
                rec=recall_score(y_test, pred), base=(y_test == 0).mean(), cm=confusion_matrix(y_test, pred))
# endregion

# endregion

# region 4) Matplotlib: الرسومات البيانية
# region 4-أ) شكل الرسومات
matplotlib.rcParams.update({'font.size': 9, 'figure.facecolor': CARD, 'axes.facecolor': CARD,
    'axes.edgecolor': '#cbd5e1', 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlecolor': TEXT,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#e2e8f0', 'grid.linewidth': 0.8, 'axes.axisbelow': True,})
# endregion

# region 4-ب) دوال الرسم
def bar(ax, names, values, color, title, fmt='{:,.0f}'):
    b = ax.bar(names, values, color=color, width=0.6)
    ax.bar_label(b, labels=[fmt.format(v) for v in values], fontsize=8, color=TEXT)
    ax.set_title(title)
    ax.margins(y=0.15)

def overview_figure(df, color):
    fig = Figure(layout='constrained')
    ax = fig.subplots(2, 3)
    miss = df.isnull().sum()
    miss = miss[miss > 0].sort_values()
    if len(miss):
        b = ax[0, 0].barh(miss.index, miss.values, color=color, height=0.6)
        ax[0, 0].bar_label(b, fmt='{:,.0f}', fontsize=8, color=TEXT)
        ax[0, 0].margins(x=0.25)
        ax[0, 0].grid(axis='y', visible=False); ax[0, 0].grid(axis='x')
    else:
        ax[0, 0].text(0.5, 0.5, 'No missing values', ha='center', va='center',
                      transform=ax[0, 0].transAxes, color=GREEN, fontsize=11, fontweight='bold')
        ax[0, 0].set_xticks([]); ax[0, 0].set_yticks([]); ax[0, 0].grid(False)
    ax[0, 0].set_title('Missing values')
    dup = df.duplicated().sum()
    bar(ax[0, 1], ['Unique', 'Duplicated'], [len(df) - dup, dup], color, 'Duplicates')
    c = df['is_canceled'].value_counts().sort_index()
    bar(ax[0, 2], ['Not canceled', 'Canceled'], c.values, color, 'Target: is_canceled')
    ax[1, 0].boxplot(df['adr'], patch_artist=True, widths=0.5,
                     boxprops=dict(facecolor=color, alpha=0.35, edgecolor=color), medianprops=dict(color=TEXT, lw=1.5),
                     whiskerprops=dict(color=color), capprops=dict(color=color),
                     flierprops=dict(marker='o', markersize=3, markerfacecolor=color, markeredgecolor='none', alpha=0.5))
    ax[1, 0].set_xticks([]); ax[1, 0].set_title('Price per night (outliers)')
    ax[1, 1].hist(df['lead_time'], bins=50, color=color, edgecolor=CARD, linewidth=0.5)
    ax[1, 1].set_title('Lead time (days)')
    r = df.groupby('hotel')['is_canceled'].mean() * 100
    bar(ax[1, 2], list(r.index), r.values, color, 'Cancellation rate by hotel', '{:.1f}%')
    return fig

def model_figure(res):
    fig = Figure(layout='constrained')
    a, b = fig.subplots(1, 2)
    a.plot(res['ks'], res['scores'], marker='o', lw=2.5, ms=7, color=BLUE)
    best = max(res['scores'])
    a.scatter([res['best_k']], [best], s=150, color=ORANGE, zorder=5, edgecolor='white', linewidth=1.5)
    a.set_title(f"Choosing K (best = {res['best_k']})")
    a.set_xlabel('K'); a.set_ylabel('Validation accuracy')
    a.set_xticks(res['ks'])
    cm = res['cm']
    b.imshow(cm, cmap='Blues'); b.grid(False)
    for s in b.spines.values():
        s.set_visible(False)
    for i in range(2):
        for j in range(2):
            b.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=13, fontweight='bold',
                   color='white' if cm[i, j] > cm.max() / 2 else TEXT)
    b.set_xticks([0, 1], ['Not canceled', 'Canceled']); b.set_yticks([0, 1], ['Not canceled', 'Canceled'])
    b.set_xlabel('Predicted'); b.set_ylabel('Actual'); b.set_title('Confusion matrix')
    return fig
# endregion

# endregion

# region 5) Tkinter: الواجهة الرسومية (GUI) كلها

def setup_style(root):
    s = ttk.Style(root)
    s.theme_use('clam')
    # Notebook
    s.configure('TNotebook', background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0),
                bordercolor=BORDER, lightcolor=BG, darkcolor=BG)
    s.configure('TNotebook.Tab', padding=(18, 10), font=font(10), background='#e2e8f0', foreground=MUTED,
                borderwidth=0, bordercolor=BORDER, lightcolor='#e2e8f0', darkcolor='#e2e8f0')
    s.map('TNotebook.Tab', background=[('selected', CARD), ('active', '#f8fafc')],
          foreground=[('selected', BLUE), ('active', TEXT)],
          lightcolor=[('selected', CARD)], darkcolor=[('selected', CARD)], expand=[('selected', (0, 0, 0, 0))])
    # Tables
    s.configure('Treeview', background=CARD, fieldbackground=CARD, foreground=TEXT, rowheight=28,
                borderwidth=0, font=font(9))
    s.configure('Treeview.Heading', background='#f1f5f9', foreground=TEXT, font=font(9, 'bold'),
                relief='flat', padding=(8, 7), borderwidth=0)
    s.map('Treeview', background=[('selected', '#dbeafe')], foreground=[('selected', TEXT)])
    s.map('Treeview.Heading', background=[('active', '#e2e8f0')])
    s.configure('Vertical.TScrollbar', background='#cbd5e1', troughcolor=BG, bordercolor=BG,
                arrowcolor=MUTED, relief='flat')
    s.configure('Horizontal.TScrollbar', background='#cbd5e1', troughcolor=BG, bordercolor=BG,
                arrowcolor=MUTED, relief='flat')
    # Buttons
    s.configure('Accent.TButton', background=BLUE, foreground='#ffffff', font=font(10, 'bold'),
                padding=(20, 9), borderwidth=0, focusthickness=0, focuscolor=BLUE)
    s.map('Accent.TButton', background=[('pressed', '#1d4ed8'), ('active', '#1e40af')],
          foreground=[('disabled', '#ffffff')])
    # Inputs
    for w in ('TEntry', 'TCombobox'):
        s.configure(w, fieldbackground='#ffffff', foreground=TEXT, bordercolor='#cbd5e1',
                    lightcolor='#cbd5e1', darkcolor='#cbd5e1', padding=6)
        s.map(w, bordercolor=[('focus', BLUE)], lightcolor=[('focus', BLUE)], darkcolor=[('focus', BLUE)])
    s.configure('TCombobox', arrowcolor=MUTED, background='#f1f5f9')
    s.map('TCombobox', fieldbackground=[('readonly', '#ffffff')], foreground=[('readonly', TEXT)])
    # Progress bars
    s.configure('Side.Horizontal.TProgressbar', troughcolor=SIDE_HOVER, background=BLUE, bordercolor=SIDE_HOVER,
                lightcolor=BLUE, darkcolor=BLUE, thickness=6)
    for name, col in (('Good', GREEN), ('Bad', RED), ('Idle', '#cbd5e1')):
        s.configure(f'{name}.Horizontal.TProgressbar', troughcolor='#e2e8f0', background=col, bordercolor='#e2e8f0',
                    lightcolor=col, darkcolor=col, thickness=14)
    root.option_add('*TCombobox*Listbox.font', font(10))
    root.option_add('*TCombobox*Listbox.selectBackground', BLUE)

def font(size=10, weight='normal'):
    return (FONT, size, weight)

def card(parent):
    return tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1, bd=0)

def label(parent, text, size=10, weight='normal', fg=TEXT, bg=CARD, **kw):
    return tk.Label(parent, text=text, font=font(size, weight), fg=fg, bg=bg, **kw)

def kpi_row(parent, items):
    """Row of KPI cards: items = [(title, value, accent_color), ...]"""
    row = tk.Frame(parent, bg=BG)
    row.pack(fill='x', pady=(0, 12))
    for i, (title, value, color) in enumerate(items):
        row.columnconfigure(i, weight=1, uniform='kpi')
        c = card(row)
        c.grid(row=0, column=i, sticky='nsew', padx=(0 if i == 0 else 6, 0 if i == len(items) - 1 else 6))
        tk.Frame(c, bg=color, height=3).pack(fill='x')
        label(c, title.upper(), 8, 'bold', MUTED).pack(anchor='w', padx=14, pady=(10, 0))
        label(c, value, 20, 'bold', TEXT).pack(anchor='w', padx=14, pady=(0, 12))

def kv_card(parent, rows):
    """Card with 'key -> wrapped value' rows."""
    c = card(parent)
    c.pack(fill='x', pady=(0, 12))
    c.columnconfigure(0, minsize=190)
    c.columnconfigure(1, weight=1)
    vals = []
    for i, (k, v) in enumerate(rows):
        label(c, k, 10, 'bold').grid(row=i, column=0, sticky='nw', padx=(16, 12), pady=9)
        lv = label(c, v, 10, 'normal', MUTED, justify='left', anchor='w')
        lv.grid(row=i, column=1, sticky='nw', padx=(0, 16), pady=9)
        vals.append(lv)
    c.bind('<Configure>', lambda e: [l.config(wraplength=max(200, e.width - 240)) for l in vals])
    return c

class StepItem(tk.Frame):
    """Sidebar step with a numbered badge. States: locked / ready / done."""

    def __init__(self, parent, num, title, desc, command):
        super().__init__(parent, bg=SIDE_BG)
        self.num, self.command = num, command
        self.state, self.busy = 'locked', False
        self.badge = tk.Canvas(self, width=30, height=30, bg=SIDE_BG, highlightthickness=0)
        self.badge.grid(row=0, column=0, rowspan=2, padx=(14, 12), pady=10)
        self.oval = self.badge.create_oval(2, 2, 28, 28, outline='')
        self.num_txt = self.badge.create_text(15, 15, text=str(num), font=font(10, 'bold'))
        self.title = tk.Label(self, text=title, anchor='w', font=font(10, 'bold'))
        self.title.grid(row=1 - 1, column=1, sticky='sw', pady=(10, 0))
        self.desc = tk.Label(self, text=desc, anchor='w', font=font(8))
        self.desc.grid(row=1, column=1, sticky='nw', pady=(0, 10))
        self.columnconfigure(1, weight=1)
        for w in (self, self.badge, self.title, self.desc):
            w.bind('<Button-1>', self._click)
            w.bind('<Enter>', lambda e: self.paint(hover=True))
            w.bind('<Leave>', lambda e: self.paint())
        self.paint()

    @property
    def enabled(self):
        return self.state != 'locked' and not self.busy

    def set_state(self, s):
        self.state = s
        self.paint()

    def set_busy(self, b):
        self.busy = b
        self.paint()

    def _click(self, _):
        if self.enabled:
            self.command()

    def paint(self, hover=False):
        bg = SIDE_HOVER if (hover and self.enabled) else SIDE_BG
        if self.state == 'locked' or self.busy:
            oval, num_fg, t_fg, d_fg = SIDE_HOVER, '#64748b', '#64748b', '#475569'
            if self.busy and self.state != 'locked':
                oval = '#334155'
        else:
            oval = GREEN if self.state == 'done' else BLUE
            num_fg, t_fg, d_fg = '#ffffff', '#f1f5f9', '#94a3b8'
        self.configure(bg=bg, cursor='hand2' if self.enabled else 'arrow')
        self.badge.configure(bg=bg, cursor='hand2' if self.enabled else 'arrow')
        self.badge.itemconfigure(self.oval, fill=oval)
        self.badge.itemconfigure(self.num_txt, fill=num_fg, text='\u2713' if self.state == 'done' else str(self.num))
        self.title.configure(bg=bg, fg=t_fg, cursor='hand2' if self.enabled else 'arrow')
        self.desc.configure(bg=bg, fg=d_fg, cursor='hand2' if self.enabled else 'arrow')

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        global FONT
        avail = set(tkfont.families())
        for cand in ('Segoe UI', 'SF Pro Text', 'Helvetica Neue', 'Inter', 'Roboto', 'Ubuntu', 'DejaVu Sans'):
            if cand in avail:
                FONT = cand
                break
        self.title('Hotel Booking Cancellation - Data Science Project')
        self.geometry('1320x820')
        self.minsize(1100, 700)
        self.configure(bg=BG)
        setup_style(self)
        self.raw = self.df = self.data = self.res = None
        side = tk.Frame(self, bg=SIDE_BG, width=270)
        side.pack(side='left', fill='y')
        side.pack_propagate(False)
        brand = tk.Frame(side, bg=SIDE_BG)
        brand.pack(fill='x', padx=18, pady=(24, 22))
        tk.Label(brand, text='H', bg=BLUE, fg='white', font=font(15, 'bold'), width=2).pack(side='left', ipady=4)
        names = tk.Frame(brand, bg=SIDE_BG)
        names.pack(side='left', padx=12)
        tk.Label(names, text='Hotel Booking', bg=SIDE_BG, fg='#f8fafc', font=font(13, 'bold')).pack(anchor='w')
        tk.Label(names, text='Cancellation Predictor', bg=SIDE_BG, fg='#94a3b8', font=font(9)).pack(anchor='w')
        tk.Label(side, text='WORKFLOW', bg=SIDE_BG, fg='#475569', font=font(8, 'bold')).pack(anchor='w', padx=20, pady=(0, 6))
        defs = [('Load & Visualize', 'Import the raw dataset', self.load),
                ('Clean Data', 'Fix missing values & outliers', self.clean),
                ('Visualize After', 'Compare with the raw data', self.after_viz),
                ('Preprocessing', 'Encode & scale features', self.prepare),
                ('Train KNN Model', 'Tune K and evaluate', self.train)]
        self.steps = []
        for i, (t, d, cmd) in enumerate(defs, start=1):
            it = StepItem(side, i, t, d, cmd)
            it.pack(fill='x', padx=10, pady=2)
            self.steps.append(it)
        self.steps[0].set_state('ready')
        foot = tk.Frame(side, bg=SIDE_BG)
        foot.pack(side='bottom', fill='x', padx=20, pady=20)
        self.progress = ttk.Progressbar(foot, mode='indeterminate', style='Side.Horizontal.TProgressbar')
        self.progress.pack(side='bottom', fill='x', pady=(10, 0))
        self.status = tk.Label(foot, text='Start with step 1', bg=SIDE_BG, fg='#94a3b8', font=font(9),
                               wraplength=225, justify='left', anchor='w')
        self.status.pack(side='bottom', fill='x')
        tk.Label(foot, text='STATUS', bg=SIDE_BG, fg='#475569', font=font(8, 'bold')).pack(side='bottom', anchor='w', pady=(0, 4))
        content = tk.Frame(self, bg=BG)
        content.pack(side='right', fill='both', expand=True)
        head = tk.Frame(content, bg=BG)
        head.pack(fill='x', padx=24, pady=(20, 8))
        self.h_title = tk.Label(head, bg=BG, fg=TEXT, font=font(20, 'bold'), anchor='w')
        self.h_title.pack(anchor='w')
        self.h_sub = tk.Label(head, bg=BG, fg=MUTED, font=font(10), anchor='w')
        self.h_sub.pack(anchor='w')
        self.tabs = ttk.Notebook(content)
        self.tabs.pack(fill='both', expand=True, padx=(24, 24), pady=(4, 20))
        self.pages = {}
        self.home()

    def set_header(self, title, sub):
        self.h_title['text'], self.h_sub['text'] = title, sub

    def page(self, name):
        """Create (or reset) a tab and select it. Returns the inner frame to fill."""
        if name not in self.pages:
            outer = tk.Frame(self.tabs, bg=BG)
            self.pages[name] = outer
            self.tabs.add(outer, text=f'  {name}  ')
        outer = self.pages[name]
        for w in outer.winfo_children():
            w.destroy()
        inner = tk.Frame(outer, bg=BG)
        inner.pack(fill='both', expand=True, padx=18, pady=16)
        self.tabs.select(outer)
        return inner

    def chart(self, parent, fig):
        box = card(parent)
        box.pack(fill='both', expand=True)
        canvas = FigureCanvasTkAgg(fig, master=box)
        canvas.draw()
        w = canvas.get_tk_widget()
        w.configure(bg=CARD)
        w.pack(fill='both', expand=True, padx=8, pady=8)

    def table(self, parent, frame, height=8, stretch=False, expand=True):
        box = card(parent)
        box.pack(fill='both', expand=expand, pady=(0, 12))
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        cols = list(frame.columns)
        t = ttk.Treeview(box, columns=cols, show='headings', height=height)
        for c in cols:
            t.heading(c, text=c, anchor='w')
            t.column(c, width=130, stretch=stretch, anchor='w')
        t.tag_configure('odd', background='#f8fafc')
        for n, row in enumerate(frame.itertuples(index=False)):
            t.insert('', 'end', values=list(row), tags=('odd',) if n % 2 else ())
        sy = ttk.Scrollbar(box, orient='vertical', command=t.yview)
        sx = ttk.Scrollbar(box, orient='horizontal', command=t.xview)
        t.configure(xscrollcommand=sx.set, yscrollcommand=sy.set)
        t.grid(row=0, column=0, sticky='nsew', padx=1, pady=1)
        sy.grid(row=0, column=1, sticky='ns')
        sx.grid(row=1, column=0, sticky='ew')

    def advance(self, i, msg):
        """Mark step i as done and unlock the next one."""
        self.steps[i].set_state('done')
        if i + 1 < len(self.steps) and self.steps[i + 1].state == 'locked':
            self.steps[i + 1].set_state('ready')
        self.status['text'] = msg

    def reset_from(self, i):
        for s in self.steps[i:]:
            s.set_state('locked')

    def home(self):
        self.set_header('Welcome', 'Predict hotel booking cancellations with a K-Nearest-Neighbors model')
        f = self.page('Home')
        c = card(f)
        c.pack(fill='x')
        label(c, 'Get started', 15, 'bold').pack(anchor='w', padx=22, pady=(20, 4))
        label(c, 'Follow the five steps in the sidebar, from loading the data to making live predictions.',
              10, fg=MUTED).pack(anchor='w', padx=22)
        for n, (t, d) in enumerate([('Load & Visualize', 'Import the CSV and explore the raw data'),
                                    ('Clean Data', 'Remove duplicates, fill gaps, drop invalid rows'),
                                    ('Visualize After', 'Compare the data before and after cleaning'),
                                    ('Preprocessing', 'Encode categories and scale numeric features'),
                                    ('Train KNN Model', 'Tune K, evaluate, then predict new bookings')], start=1):
            r = tk.Frame(c, bg=CARD)
            r.pack(fill='x', padx=22, pady=7)
            tk.Label(r, text=str(n), bg='#dbeafe', fg=BLUE, font=font(10, 'bold'), width=3).pack(side='left', ipady=3)
            tx = tk.Frame(r, bg=CARD)
            tx.pack(side='left', padx=12)
            label(tx, t, 10, 'bold').pack(anchor='w')
            label(tx, d, 9, fg=MUTED).pack(anchor='w')
        ttk.Button(c, text='Load dataset  \u2192', style='Accent.TButton', command=self.load).pack(
            anchor='w', padx=22, pady=(14, 22))

    def load(self):
        path = DEFAULT_FILE
        if not path.exists():
            path = filedialog.askopenfilename(title='Choose hotel_bookings_raw.csv', filetypes=[('CSV', '*.csv')])
            if not path:
                return
        try:
            raw = pd.read_csv(path)
            if not {'is_canceled', 'adr', 'company'} <= set(raw.columns):
                raise ValueError('This is not the hotel bookings dataset.')
        except Exception as e:
            messagebox.showerror('Error', str(e)); return
        self.raw, self.df, self.data, self.res = raw, None, None, None
        self.reset_from(1)
        for name in list(self.pages):
            self.tabs.forget(self.pages.pop(name))
        self.set_header('Data Overview', 'Raw dataset before any processing')
        f = self.page('Raw data')
        kpi_row(f, [('Rows', f'{len(raw):,}', BLUE), ('Columns', str(raw.shape[1]), PURPLE),
                    ('Missing cells', f'{int(raw.isnull().sum().sum()):,}', ORANGE),
                    ('Duplicated rows', f'{int(raw.duplicated().sum()):,}', RED)])
        label(f, 'First 100 rows', 10, 'bold', MUTED, bg=BG).pack(anchor='w', pady=(0, 6))
        self.table(f, raw.head(100).fillna('NaN'), 14)
        self.chart(self.page('Before cleaning'), overview_figure(raw, ORANGE))
        self.advance(0, 'Dataset loaded. Next: step 2')

    def clean(self):
        self.df = clean_data(self.raw)
        self.data = self.res = None
        self.reset_from(2)
        for name in ['After cleaning', 'Preprocessing', 'Model results', 'Predict']:
            if name in self.pages:
                self.tabs.forget(self.pages.pop(name))
        self.set_header('Data Cleaning', 'What changed between the raw and the cleaned dataset')
        r, d = self.raw, self.df
        rows = [('Rows', f'{len(r):,}', f'{len(d):,}'), ('Columns', r.shape[1], d.shape[1]),
                ('Missing values', f'{r.isnull().sum().sum():,}', d.isnull().sum().sum()),
                ('Duplicated rows', f'{r.duplicated().sum():,}', d.duplicated().sum()),
                ('Max price', f'{r["adr"].max():,.0f}', f'{d["adr"].max():,.0f}')]
        f = self.page('Cleaning')
        kpi_row(f, [('Rows removed', f'{len(r) - len(d):,}', RED), ('Rows kept', f'{len(d):,}', GREEN),
                    ('Missing values fixed', f'{int(r.isnull().sum().sum() - d.isnull().sum().sum()):,}', BLUE)])
        self.table(f, pd.DataFrame(rows, columns=['Metric', 'Before', 'After']), 5, stretch=True, expand=False)
        done = card(f)
        done.pack(fill='x', pady=(0, 12))
        label(done, 'What was done', 11, 'bold').pack(anchor='w', padx=18, pady=(14, 6))
        for t in ['Removed duplicated rows', "Dropped 'company' (about 94% empty)",
                  "Filled 'agent' with 0, 'children' with median, 'country' with 'Unknown'",
                  "Changed meal 'Undefined' to 'SC'", 'Removed bookings with no guests and invalid prices']:
            row = tk.Frame(done, bg=CARD)
            row.pack(fill='x', padx=18, pady=3)
            label(row, '\u2713', 10, 'bold', GREEN).pack(side='left')
            label(row, t, 10, fg=MUTED).pack(side='left', padx=8)
        tk.Frame(done, bg=CARD, height=10).pack()

        def save():
            p = filedialog.asksaveasfilename(defaultextension='.csv', initialfile='hotel_bookings_clean.csv')
            if p:
                self.df.to_csv(p, index=False)
        ttk.Button(f, text='Save clean CSV', style='Accent.TButton', command=save).pack(anchor='w')
        self.advance(1, 'Data cleaned. Next: step 3')

    def after_viz(self):
        self.set_header('After Cleaning', 'Same overview charts on the cleaned dataset')
        self.chart(self.page('After cleaning'), overview_figure(self.df, BLUE))
        self.advance(2, 'Next: step 4')

    def prepare(self):
        self.data = preprocess(self.df)
        (X_train, X_test, _, _), prep, num, cat = self.data
        encoded = prep.fit_transform(X_train).shape[1]
        self.set_header('Preprocessing', 'Feature engineering pipeline and train/test split')
        f = self.page('Preprocessing')
        kpi_row(f, [('Train rows', f'{len(X_train):,}', BLUE), ('Test rows', f'{len(X_test):,}', PURPLE),
                    ('Features after encoding', f'{encoded:,}', ORANGE), ('Leakage columns removed', str(len(LEAK)), RED)])
        kv_card(f, [('Removed leakage columns', ', '.join(LEAK)),
                    (f'One-Hot Encoding ({len(cat)} columns)', ', '.join(cat)),
                    (f'StandardScaler ({len(num)} columns)', ', '.join(num)),
                    ('Join', 'Not needed, all data is in one table.')])
        self.advance(3, 'Ready to train. Next: step 5')

    def train(self):
        for s in self.steps:
            s.set_busy(True)
        self.progress.start(12)
        out = {}
        split, prep = self.data[0], self.data[1]

        def work():
            try:
                out['res'] = train_model(split, prep, lambda m: out.__setitem__('msg', m))
            except Exception as e:
                out['err'] = str(e)
        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def check():
            self.status['text'] = out.get('msg', 'Training ...')
            if thread.is_alive():
                self.after(200, check); return
            self.progress.stop()
            for s in self.steps:
                s.set_busy(False)
            if 'err' in out:
                messagebox.showerror('Error', out['err']); return
            self.show_results(out['res'])
        check()

    def show_results(self, res):
        self.res = res
        self.set_header('Model Results', f"KNN classifier, best K = {res['best_k']}")
        f = self.page('Model results')
        kpi_row(f, [('Accuracy', f"{res['acc']:.1%}", BLUE), ('Baseline', f"{res['base']:.1%}", '#94a3b8'),
                    ('Precision (canceled)', f"{res['prec']:.1%}", PURPLE),
                    ('Recall (canceled)', f"{res['rec']:.1%}", ORANGE), ('Best K', str(res['best_k']), GREEN)])
        self.chart(f, model_figure(res))
        self.predict_page()
        self.tabs.select(self.pages['Model results'])
        self.advance(4, 'Done. Try the "Predict" tab.')

    def predict_page(self):
        f = self.page('Predict')
        X = self.data[0][0]
        f.columnconfigure(0, weight=3)
        f.columnconfigure(1, weight=2)
        f.rowconfigure(0, weight=1)
        form = card(f)
        form.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        form.columnconfigure(0, weight=1, uniform='f')
        form.columnconfigure(1, weight=1, uniform='f')
        label(form, 'Booking details', 13, 'bold').grid(row=0, column=0, columnspan=2, sticky='w', padx=18, pady=(18, 0))
        label(form, 'Fields not shown here use the most typical values.', 9, fg=MUTED).grid(
            row=1, column=0, columnspan=2, sticky='w', padx=18, pady=(0, 6))
        fields = [('hotel', 'Hotel', 'list'), ('lead_time', 'Lead time (days)', int), ('adr', 'Price per night', float),
                  ('adults', 'Adults', int), ('stays_in_week_nights', 'Week nights', int),
                  ('stays_in_weekend_nights', 'Weekend nights', int), ('market_segment', 'Market segment', 'list'),
                  ('deposit_type', 'Deposit type', 'list'), ('customer_type', 'Customer type', 'list'),
                  ('previous_cancellations', 'Previous cancellations', int),
                  ('total_of_special_requests', 'Special requests', int)]
        typical = {c: (X[c].median() if X[c].dtype.kind in 'if' else X[c].mode()[0]) for c in X.columns}
        inputs = {}
        last_row = 2
        for i, (col, lab, kind) in enumerate(fields):
            r, c = divmod(i, 2)
            last_row = r + 2
            cell = tk.Frame(form, bg=CARD)
            cell.grid(row=last_row, column=c, sticky='ew', padx=18, pady=8)
            label(cell, lab, 9, 'bold', MUTED).pack(anchor='w')
            if kind == 'list':
                w = ttk.Combobox(cell, values=sorted(X[col].unique()), state='readonly')
                w.set(typical[col])
            else:
                w = ttk.Entry(cell)
                w.insert(0, str(kind(round(typical[col]))))
            w.pack(fill='x', pady=(4, 0))
            inputs[col] = (w, kind)
        # Result panel
        res = card(f)
        res.grid(row=0, column=1, sticky='nsew', padx=(8, 0))
        label(res, 'Prediction', 13, 'bold').pack(anchor='w', padx=18, pady=(18, 0))
        label(res, 'Cancellation risk for this booking', 9, fg=MUTED).pack(anchor='w', padx=18)
        verdict = label(res, 'No prediction yet', 14, 'bold', MUTED, wraplength=300, justify='left')
        verdict.pack(anchor='w', padx=18, pady=(44, 0))
        score = label(res, '\u2014', 44, 'bold', MUTED)
        score.pack(anchor='w', padx=18)
        bar_w = ttk.Progressbar(res, style='Idle.Horizontal.TProgressbar', maximum=100, value=0)
        bar_w.pack(fill='x', padx=18, pady=(6, 4))
        label(res, 'cancel score (0% = safe, 100% = very likely canceled)', 8, fg=MUTED).pack(anchor='w', padx=18)

        def predict():
            row = dict(typical)
            try:
                for col, (w, kind) in inputs.items():
                    row[col] = w.get() if kind == 'list' else kind(w.get())
                    if kind != 'list' and not 0 <= row[col] <= 1000:
                        raise ValueError
            except ValueError:
                messagebox.showerror('Invalid input', 'Please enter numbers between 0 and 1000.'); return
            p = self.res['model'].predict_proba(pd.DataFrame([row])[X.columns])[0, 1]
            bad = p > 0.5
            color = RED if bad else GREEN
            verdict.config(text='Likely to be CANCELED' if bad else 'Likely NOT canceled', fg=color)
            score.config(text=f'{p:.0%}', fg=color)
            bar_w.config(style='Bad.Horizontal.TProgressbar' if bad else 'Good.Horizontal.TProgressbar', value=p * 100)
        ttk.Button(form, text='Predict', style='Accent.TButton', command=predict).grid(
            row=last_row + 1, column=0, columnspan=2, sticky='w', padx=18, pady=(12, 20))
if __name__ == '__main__':
    if sys.platform == 'win32':  # crisp text on high-DPI Windows screens
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    App().mainloop()
# endregion
