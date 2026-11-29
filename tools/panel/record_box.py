"""제어판 '영상 촬영': Go2 내장 머리 카메라 영상을 NX 에서 녹화해 이름을 붙여 저장한다.

제어판에는 작은 칸(RecordBox: 상태 + '영상 촬영 창' 버튼)만 있고, 촬영은 따로 뜨는 창(CaptureWindow)에서 한다.
    ┌ 미리보기 (2 fps) ─────────────┐ ┌ 촬영 목록 (클릭 = 제목) ┐
    │                                │ │ ✓ stand_3m_none          │
    │                                │ │   lie_3m_none   ← 다음   │
    └────────────────────────────────┘ └──────────────────────────┘
    ● 녹화 중 00:07 / 10 초   →  10 초 뒤 NX 가 스스로 정지·저장, 목록에 ✓, 다음 항목으로
    제목 [lie_3m_none]  자세▾ 거리▾ 가림▾ 메모  ☐ 사람 없는 장면 장소▾
    [● 녹화 (F9)]  ☑자동 정지 [10] 초 [10초][1분][3분][10분]  [방금 것 지우기]  [미리보기]
    (자동 정지 끄기 = 시간 제한 없음, F9 다시 누르면 정지 → 저장)
한 클립 = 목록에서 고르고 F9 한 번. 자동 정지·저장은 NX(rec.sh)가 하므로 Wi-Fi 가 끊겨도 저장된다.
녹화·미리보기는 NX 의 tools/panel/rec.sh (remote.sh rec ...). 저장: NX ~/Desktop/3DOG/cv/data/baseline/<이름>.mp4
촬영 목록: tools/panel/shot_list.txt (한 줄에 이름 하나, # 은 주석) — 고쳐 쓰면 창을 다시 열 때 반영.
"""
import base64
import re
import time
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QKeySequence, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                             QListWidgetItem, QMessageBox, QPushButton, QShortcut, QSpinBox, QVBoxLayout, QWidget)

POSES = [("stand", "서 있음"), ("sit", "앉음"), ("crouch", "쪼그림"), ("lie", "바로 누움"), ("prone", "엎드림"),
         ("side", "옆으로 누움"), ("slump", "웅크리고 쓰러짐")]
DISTS = ["1m", "2m", "3m", "5m", "8m"]
OCCLS = [("none", "안 가려짐"), ("part", "절반쯤 가려짐"), ("heavy", "팔다리·머리만 보임")]
PLACES = ["lab", "corridor", "lobby", "room", "office", "stairs", "toilet", "storage", "clutter"]
RULE = re.compile(r"^((stand|sit|crouch|lie|prone|side|slump)_\d+m_(none|part|heavy)|empty_[a-z0-9]+)(_[a-z0-9]+)*$")
SHOT_LIST = Path(__file__).resolve().parent / "shot_list.txt"
DEFAULT_SHOTS = """# 사람 검출 기준 성능 촬영 목록 (한 줄에 이름 하나). 로봇은 서 있는 자세로 고정, 클립 내내 같은 상황 유지.
stand_3m_none
stand_8m_none
lie_3m_none
lie_8m_none
prone_3m_none
prone_8m_none
slump_3m_none
slump_8m_none
lie_3m_part
lie_3m_heavy
prone_3m_part
prone_3m_heavy
empty_lab
empty_corridor
empty_lobby
empty_clutter
empty_office
"""
GREEN, RED, GREY, ORANGE = "#1f9d55", "#d64545", "#8a8f98", "#d97a00"


def clean(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]", "", s.strip().lower().replace(" ", "_"))).strip("_")


def dot(color):
    return '<span style="color:%s; font-size:16px">●</span>' % color


def load_shots():
    if not SHOT_LIST.exists():
        SHOT_LIST.write_text(DEFAULT_SHOTS)
    return [clean(ln) for ln in SHOT_LIST.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def count_saved(shot, saved):
    """Saved files for a list item: the name itself, or name_2, name_3 … (a repeat take)."""
    return sum(1 for s in saved if s == shot or re.fullmatch(re.escape(shot) + r"_\d+", s))


class CaptureWindow(QWidget):
    def __init__(self, ssh, say):
        super().__init__(None, Qt.Window)
        self.setWindowTitle("영상 촬영 — Go2 머리 카메라")
        self.resize(1100, 720)
        self.ssh, self.say = ssh, say
        self.st, self.saved, self.last_seen = {}, [], None
        self.snap_busy = self.status_busy = False
        self.t_rec0, self.rec_for = 0.0, 0
        self.preview_on = True

        top = QHBoxLayout()
        left = QVBoxLayout()
        self.view = QLabel("미리보기 준비 중 …")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(640, 360)
        self.view.setStyleSheet("background:#111; color:#aaa; border-radius:6px")
        left.addWidget(self.view, 1)
        self.lb_state = QLabel()
        f = QFont()
        f.setPointSize(14)
        self.lb_state.setFont(f)
        left.addWidget(self.lb_state)
        top.addLayout(left, 3)

        right = QVBoxLayout()
        right.addWidget(QLabel("<b>촬영 목록</b> (클릭하면 제목이 됩니다 · ✓ = 저장됨)"))
        self.shots = QListWidget()
        self.shots.itemClicked.connect(lambda it: self.set_title(it.data(Qt.UserRole), from_list=True))
        right.addWidget(self.shots, 1)
        self.lb_count = QLabel("")
        self.lb_count.setStyleSheet("color:#555")
        right.addWidget(self.lb_count)
        top.addLayout(right, 1)

        # 제목
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("제목"))
        self.title = QLineEdit()
        self.title.setPlaceholderText("목록에서 고르거나, 아래에서 고르거나, 직접 입력 — 예: lie_3m_none, empty_corridor")
        f2 = QFont()
        f2.setPointSize(13)
        self.title.setFont(f2)
        row1.addWidget(self.title, 1)

        row2 = QHBoxLayout()
        self.pose, self.dist, self.occl = QComboBox(), QComboBox(), QComboBox()
        for k, ko in POSES:
            self.pose.addItem("%s  %s" % (k, ko), k)
        for d in DISTS:
            self.dist.addItem(d, d)
        for k, ko in OCCLS:
            self.occl.addItem("%s  %s" % (k, ko), k)
        self.pose.setCurrentIndex(3)
        self.dist.setCurrentIndex(2)
        self.memo = QLineEdit()
        self.memo.setPlaceholderText("메모 (dark, desk …)")
        self.memo.setMaximumWidth(140)
        self.empty = QCheckBox("사람 없는 장면")
        self.place = QComboBox()
        self.place.setEditable(True)
        self.place.addItems(PLACES)
        self.place.setEnabled(False)
        for lb, w in [("자세", self.pose), ("거리", self.dist), ("가림", self.occl), ("메모", self.memo)]:
            row2.addWidget(QLabel(lb))
            row2.addWidget(w)
        row2.addSpacing(12)
        row2.addWidget(self.empty)
        row2.addWidget(self.place)
        row2.addStretch(1)
        for w in (self.pose, self.dist, self.occl):
            w.activated.connect(self.compose)
        self.place.activated.connect(self.compose)
        self.place.lineEdit().textEdited.connect(self.compose)
        self.memo.textEdited.connect(self.compose)
        self.empty.toggled.connect(self.on_empty)

        # 버튼
        row3 = QHBoxLayout()
        self.b_rec = QPushButton()
        self.b_rec.setMinimumHeight(48)
        self.b_rec.setMinimumWidth(260)
        self.b_rec.clicked.connect(self.toggle)
        row3.addWidget(self.b_rec)
        self.auto = QCheckBox("자동 정지·저장")
        self.auto.setChecked(True)
        self.auto.setToolTip("끄면 시간 제한 없이 녹화 → 녹화 버튼(F9)을 다시 눌러 정지·저장")
        self.dur = QSpinBox()
        self.dur.setRange(2, 1800)            # 최대 30 분 (시연 촬영)
        self.dur.setValue(10)
        self.dur.setSingleStep(10)
        self.dur.setSuffix(" 초")
        self.dur.setToolTip("2 초 ~ 30 분. 더 길게는 '자동 정지·저장'을 끄세요")
        self.auto.toggled.connect(self.dur.setEnabled)
        row3.addWidget(self.auto)
        row3.addWidget(self.dur)
        for sec, lab in ((10, "10초"), (60, "1분"), (180, "3분"), (600, "10분")):   # 빠른 선택
            b = QPushButton(lab)
            b.setMaximumWidth(52)
            b.clicked.connect(lambda _=False, v=sec: (self.auto.setChecked(True), self.dur.setValue(v)))
            row3.addWidget(b)
        row3.addStretch(1)
        self.b_undo = QPushButton("방금 것 지우기")
        self.b_undo.clicked.connect(self.undo)
        row3.addWidget(self.b_undo)
        self.b_prev = QPushButton("미리보기 끄기")
        self.b_prev.clicked.connect(self.toggle_preview)
        row3.addWidget(self.b_prev)

        v = QVBoxLayout(self)
        v.addLayout(top, 1)
        v.addLayout(row1)
        v.addLayout(row2)
        v.addLayout(row3)
        self.lb_last = QLabel("")
        self.lb_last.setStyleSheet("color:#555")
        v.addWidget(self.lb_last)

        QShortcut(QKeySequence("F9"), self, activated=self.toggle)
        self.t_snap = QTimer(self, timeout=self.poll_snap)
        self.t_status = QTimer(self, timeout=self.poll_status)
        self.t_clock = QTimer(self, timeout=self.show_state)
        self.t_clock.start(250)
        self.load_list()
        self.show_state()

    # ------------------------------------------------------------ show / hide
    def showEvent(self, e):
        self.load_list()
        if self.preview_on:
            self.ssh.run(["rec", "preview", "start"], lambda c, o: None, timeout_ms=10000)
            self.t_snap.start(500)
        self.t_status.start(1000)
        self.poll_status()
        self.refresh_list(then=self.maybe_next)
        super().showEvent(e)

    def hideEvent(self, e):
        self.t_snap.stop()
        self.t_status.stop()        # NX 의 미리보기는 snap 이 20 초 없으면 스스로 꺼진다
        super().hideEvent(e)

    def shutdown(self):
        for t in (self.t_snap, self.t_status, self.t_clock):
            t.stop()

    # ------------------------------------------------------------ 제목
    def on_empty(self, on):
        for w in (self.pose, self.dist, self.occl):
            w.setEnabled(not on)
        self.place.setEnabled(on)
        self.compose()

    def compose(self, *_):
        memo = clean(self.memo.text())
        if self.empty.isChecked():
            parts = ["empty", clean(self.place.currentText()) or "place"]
        else:
            parts = [self.pose.currentData(), self.dist.currentData(), self.occl.currentData()]
        self.set_title("_".join(parts + ([memo] if memo else [])))

    def set_title(self, name, from_list=False):
        self.title.setText(name)
        if not from_list:
            self.shots.clearSelection()
            return
        # 고른 이름을 아래 선택 칸에도 맞춰 둔다 (메모만 바꿔 다시 찍기 쉽게)
        p = name.split("_")
        widgets = (self.pose, self.dist, self.occl, self.empty, self.place, self.memo)
        for w in widgets:
            w.blockSignals(True)
        if p[0] == "empty" and len(p) >= 2:
            self.empty.setChecked(True)
            self.place.setEditText(p[1])
            self.memo.setText("_".join(p[2:]))
        elif RULE.match(name):
            self.empty.setChecked(False)
            for w, val in ((self.pose, p[0]), (self.dist, p[1]), (self.occl, p[2])):
                i = w.findData(val)
                if i >= 0:
                    w.setCurrentIndex(i)
            self.memo.setText("_".join(p[3:]))
        for w in widgets:
            w.blockSignals(False)
        on = self.empty.isChecked()
        for w in (self.pose, self.dist, self.occl):
            w.setEnabled(not on)
        self.place.setEnabled(on)

    # ------------------------------------------------------------ 목록
    def load_list(self):
        cur = self.title.text()
        self.shots.clear()
        for s in load_shots():
            it = QListWidgetItem(s)
            it.setData(Qt.UserRole, s)
            self.shots.addItem(it)
        self.mark_list()
        if not cur:
            self.next_shot()

    def mark_list(self):
        done = 0
        for i in range(self.shots.count()):
            it = self.shots.item(i)
            s = it.data(Qt.UserRole)
            n = count_saved(s, self.saved)
            done += n > 0
            it.setText(("✓ " if n else "    ") + s + ("  ×%d" % n if n > 1 else ""))
            it.setForeground(Qt.darkGreen if n else Qt.black)
        extra = [s for s in self.saved if not any(count_saved(self.shots.item(i).data(Qt.UserRole), [s])
                                                  for i in range(self.shots.count()))]
        self.lb_count.setText("목록 %d / %d 완료 · 전체 저장 %d개%s" % (
            done, self.shots.count(), len(self.saved), (" (목록 밖 %d)" % len(extra)) if extra else ""))

    def maybe_next(self):
        """On opening: if the title is empty or an already-saved list item, move to the first unsaved item."""
        t = self.title.text()
        in_list = any(self.shots.item(i).data(Qt.UserRole) == t for i in range(self.shots.count()))
        if not t or (in_list and count_saved(t, self.saved)):
            self.next_shot()

    def next_shot(self):
        """Select the first list item with nothing saved yet."""
        for i in range(self.shots.count()):
            it = self.shots.item(i)
            if count_saved(it.data(Qt.UserRole), self.saved) == 0:
                self.shots.setCurrentItem(it)
                self.set_title(it.data(Qt.UserRole), from_list=True)
                return
        self.shots.clearSelection()

    def refresh_list(self, then=None):
        def done(code, out):
            if code == 0:
                self.saved = [ln.strip() for ln in out.splitlines() if ln.strip() and " " not in ln.strip()]
                self.mark_list()
            if then:
                then()
        self.ssh.run(["rec", "list"], done, timeout_ms=8000)

    # ------------------------------------------------------------ 상태
    def poll_status(self):
        if self.status_busy:
            return
        self.status_busy = True

        def done(code, out):
            self.status_busy = False
            st = dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)
            if "rec" not in st:
                self.st = {}
                self.show_state()
                return
            last = st.get("last", "")
            changed = self.last_seen is not None and last != self.last_seen
            self.last_seen = last
            self.st = st
            if st["rec"] == "1":
                self.t_rec0 = time.time() - float(st.get("rec_sec", 0))
                self.rec_for = int(st.get("rec_for", 0) or 0)
            if changed:                         # 저장(자동·수동)이나 지우기가 일어났다
                self.on_saved(last)
            self.show_state()
        self.ssh.run(["rec", "status"], done, timeout_ms=8000)

    def on_saved(self, last):
        if last:
            self.lb_last.setText("방금 저장: %s 초" % last.replace(" ", " · "))
        from_list = self.shots.currentItem() is not None and \
            self.shots.currentItem().data(Qt.UserRole) == self.title.text()
        self.refresh_list(then=self.next_shot if from_list else None)

    def show_state(self):
        st = self.st
        if not st:
            txt, col = "NX 연결 확인 중 …", GREY
        elif st.get("rec") == "1":
            s = int(time.time() - self.t_rec0)
            txt = "녹화 중  %02d:%02d" % (s // 60, s % 60)
            if self.rec_for:
                txt += " / %02d:%02d  →  %s 로 자동 저장" % (self.rec_for // 60, self.rec_for % 60, st.get("rec_name", ""))
            col = RED
        elif st.get("pending") == "1":
            txt, col = "정지됨 (저장 안 함, %s 초) — 녹화 버튼을 누르면 지금 제목으로 저장" % st.get("pending_sec", "?"), ORANGE
        else:
            txt, col = "대기 — 제목을 고르고 F9", GREY
        self.lb_state.setText("%s <b>%s</b>" % (dot(col), txt))
        rec = st.get("rec") == "1"
        self.b_rec.setText("■  지금 정지·저장  (F9)" if rec else ("저장  (F9)" if st.get("pending") == "1"
                                                                else "●  녹화  (F9)"))
        self.b_rec.setStyleSheet("font-size:16px; font-weight:bold; color:%s" % ("#222" if rec else RED))
        self.b_undo.setEnabled(bool(st.get("last")) and not rec)

    # ------------------------------------------------------------ 버튼
    def name_ok(self):
        name = clean(self.title.text())
        if not name:
            QMessageBox.warning(self, "제목", "제목이 비었습니다.")
            return None
        if name != self.title.text().strip():
            self.title.setText(name)
        if not RULE.match(name) and QMessageBox.question(
                self, "제목 규칙", "'%s' 는 이름 규칙과 다릅니다 (자세_거리_가림 또는 empty_장소).\n"
                "평가 표에서 자세·거리·가림으로 묶이지 않습니다. 그대로 쓸까요?" % name,
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return None
        return name

    def run(self, args):
        self.say("→ rec " + " ".join(args))
        self.b_rec.setEnabled(False)

        def done(code, out):
            self.b_rec.setEnabled(True)
            msg = out.strip() if out.strip() else ("✓ 끝" if code == 0 else "✗ 실패 (코드 %d)" % code)
            self.say(msg)
            if code != 0:
                QMessageBox.warning(self, "영상 촬영", msg)
            self.poll_status()
        self.ssh.run(["rec"] + args, done, timeout_ms=20000)

    def toggle(self):
        if not self.b_rec.isEnabled():
            return
        st = self.st
        if st.get("rec") == "1":
            name = st.get("rec_name") or self.name_ok()
            if name:
                self.run(["stopsave", name])
            return
        name = self.name_ok()
        if not name:
            return
        if st.get("pending") == "1":
            self.run(["save", name])
        elif self.auto.isChecked():
            self.run(["start", str(self.dur.value()), name])
        else:
            self.run(["start"])

    def undo(self):
        last = self.st.get("last", "").split(" ")[0]
        if last and QMessageBox.question(self, "방금 것 지우기", "'%s' 를 지울까요?" % last,
                                         QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self.run(["delete", last])
            self.lb_last.setText("지움: " + last)
            QTimer.singleShot(1500, lambda: self.refresh_list(then=self.next_shot))

    def toggle_preview(self):
        self.preview_on = not self.preview_on
        self.b_prev.setText("미리보기 끄기" if self.preview_on else "미리보기 켜기")
        if self.preview_on:
            self.ssh.run(["rec", "preview", "start"], lambda c, o: None, timeout_ms=10000)
            self.t_snap.start(500)
        else:
            self.t_snap.stop()
            self.ssh.run(["rec", "preview", "stop"], lambda c, o: None, timeout_ms=10000)
            self.view.setText("미리보기 꺼짐")

    def poll_snap(self):
        if self.snap_busy:
            return
        self.snap_busy = True

        def done(code, out):
            self.snap_busy = False
            data = out.strip()
            if code != 0 or not data or data == "none":
                if self.view.pixmap() is None:
                    self.view.setText("미리보기 기다리는 중 … (Go2 본체가 켜져 있어야 합니다)")
                return
            pm = QPixmap()
            try:
                pm.loadFromData(base64.b64decode(data.splitlines()[-1]), "JPG")
            except ValueError:
                return
            if not pm.isNull():
                self.view.setPixmap(pm.scaled(self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.ssh.run(["rec", "snap"], done, timeout_ms=5000)


class RecordBox(QGroupBox):
    """제어판 안의 작은 칸: 녹화 상태 + 촬영 창 열기."""

    def __init__(self, ssh, say):
        super().__init__("영상 촬영 (내장 머리 카메라)")
        self.ssh = ssh
        self.win = CaptureWindow(ssh, say)
        h = QHBoxLayout(self)
        self.lb = QLabel(dot(GREY) + " 상태 확인 중 …")
        h.addWidget(self.lb, 1)
        b = QPushButton("📷  영상 촬영 창")
        b.setMinimumHeight(34)
        b.setStyleSheet("font-weight:bold")
        b.clicked.connect(self.open)
        h.addWidget(b)
        self.t = QTimer(self, timeout=self.poll)
        self.t.start(5000)
        QTimer.singleShot(1500, self.poll)

    def open(self):
        self.win.show()
        self.win.raise_()
        self.win.activateWindow()

    def poll(self):
        if self.win.isVisible():
            st = self.win.st
            self.show_state(st)
            return

        def done(code, out):
            self.show_state(dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln))
        self.ssh.run(["rec", "status"], done, timeout_ms=8000)

    def show_state(self, st):
        if "rec" not in st:
            self.lb.setText(dot(GREY) + " NX 연결 안 됨")
        elif st["rec"] == "1":
            self.lb.setText(dot(RED) + " <b>녹화 중</b> %s 초 %s" % (st.get("rec_sec", "?"), st.get("rec_name", "")))
        elif st.get("pending") == "1":
            self.lb.setText(dot(ORANGE) + " 저장 안 한 영상이 있습니다 (촬영 창에서 저장)")
        else:
            self.lb.setText(dot(GREY) + " 대기 · 저장 %s개%s" % (
                st.get("saved", "?"), (" · 최근 " + st["last"].split(" ")[0]) if st.get("last") else ""))

    def shutdown(self):
        self.t.stop()
        self.win.shutdown()
        self.win.close()
