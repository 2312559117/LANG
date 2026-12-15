from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np
from PySide6.QtCore import Qt, QMimeData, QPoint, QPointF, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QApplication, QListWidget

from lockframe import timeline_media
from lockframe.ad_workspace import _filter_clips
from lockframe.timeline_media import MediaOverview, MediaSource, TimelineMedia, WorkCancel, make_request
from lockframe.v072_check import activate
from test_workflow_v9 import source, window


def pump(predicate, timeout=5):
    deadline=time.monotonic()+timeout
    while not predicate() and time.monotonic()<deadline:
        QApplication.processEvents();time.sleep(.005)
    assert predicate()


def test_progressive_film_tiles_remain_pending_and_reuse_pixmaps(window, source, tmp_path, monkeypatch):
    activate(window,[deepcopy(source)])
    bar=window.strip
    media=MediaSource.from_info(source.info)
    request=make_request(media,0,36,count=4,include_audio=False)
    first=np.full((20,30,3),32,np.uint8)
    second=np.full((20,30,3),80,np.uint8)
    previous=MediaOverview(request.key,media.identity,request.start,request.end,request.film_frames,
                           (first,),np.empty(0,np.float32),media.has_audio,complete=False)
    current=MediaOverview(request.key,media.identity,request.start,request.end,request.film_frames,
                          (first,second),np.empty(0,np.float32),media.has_audio,complete=False)
    bar._media_source=media;bar._media_key=request.key;bar._media_busy=False
    bar._accept_media(previous)
    assert bar.media_status['state']=='pending' and len(bar._media_pixmaps)==1
    key=bar._media_pixmaps[0].cacheKey()
    bar._accept_media(current)
    assert len(bar._media_pixmaps)==2 and bar._media_pixmaps[0].cacheKey()==key
    stale=replace(current,key='not-current')
    bar._accept_media(stale)
    assert bar._media_result is current
    bar._media_busy=True
    bar._accept_media(previous)
    assert bar._media_result is current
    bar._media_busy=False


def test_progressive_worker_can_cancel_without_publishing_stale_result(tmp_path, monkeypatch):
    app=QApplication.instance() or QApplication([])
    path=tmp_path/'源.avi';path.write_bytes(b'fake')
    media=MediaSource('same',str(path),str(path),10.,10,False)
    request=make_request(media,0,10,count=4,include_audio=False)
    entered=threading.Event();release=threading.Event();count=[]
    class Capture:
        def __init__(self,*args):pass
        def isOpened(self):return True
        def set(self,*args):return True
        def read(self):
            count.append(1)
            if len(count)==2:
                entered.set();release.wait(3)
            return True,np.full((32,48,3),len(count)*20,np.uint8)
        def release(self):pass
    monkeypatch.setattr(timeline_media.cv2,'VideoCapture',Capture)
    service=TimelineMedia(directory=tmp_path/'cache');received=[];service.ready.connect(received.append)
    try:
        service.request(request);assert entered.wait(3)
        pump(lambda:len(received)>=1)
        assert not received[0].complete and len(received[0].images)==1
        service.clear();release.set()
        deadline=time.monotonic()+1
        while time.monotonic()<deadline:
            app.processEvents();time.sleep(.005)
        assert len(received)==1 and not list((tmp_path/'cache').glob('*.npz'))
    finally:
        release.set();service.close()


def test_decoder_thread_parameter_falls_back_on_unsupported_backend(tmp_path, monkeypatch):
    calls=[]
    class Capture:
        def __init__(self,*args):calls.append(args)
        def isOpened(self):return len(calls)>1
        def set(self,*args):return True
        def read(self):return True,np.zeros((32,48,3),np.uint8)
        def release(self):pass
    monkeypatch.setattr(timeline_media.cv2,'VideoCapture',Capture)
    media=MediaSource('id',str(tmp_path/'source'),str(tmp_path/'source'),10.,10,False)
    request=make_request(media,0,10,count=1,include_audio=False)
    assert len(timeline_media.read_film(request,WorkCancel()))==1
    assert len(calls)==2 and len(calls[0])==3 and len(calls[1])==1


def test_filename_filter_and_views_preserve_safe_visible_selection(window, source):
    clips=[deepcopy(source) for _ in range(3)]
    for i,clip in enumerate(clips):
        clip.id=uuid.uuid4().hex
        clip.info=replace(clip.info,path=str(i)+('红车.MP4' if i!=1 else '蓝车.MP4'))
    # Only the first clip is opened; the rest are identity-only list entries.
    clips[0].info=source.info
    activate(window,clips)
    original_order=[c.id for c in window.clips]
    items=[window.clip_list.item(i) for i in range(3)]
    window._sync_ui()
    assert all(window.clip_list.item(i) is items[i] for i in range(3))
    window.asset_search.setText('蓝车')
    assert [window.clip_list.item(i).isHidden() for i in range(3)]==[True,False,True]
    window._select_visible_clips()
    assert window._selected_clip_ids()=={clips[1].id}
    assert '显示 1/3' in window.asset_count.text() and '已选 1' in window.asset_count.text()
    window.asset_search.clear()
    assert window._selected_clip_ids()=={clips[1].id}
    window.asset_view_buttons['grid'].click()
    assert window.clip_list.viewMode()==QListWidget.ViewMode.IconMode
    assert window._selected_clip_ids()=={clips[1].id} and [c.id for c in window.clips]==original_order
    assert all(window.clip_list.item(i) is items[i] for i in range(3))
    window.asset_view_buttons['list'].click()
    assert window.clip_list.viewMode()==QListWidget.ViewMode.ListMode
    _filter_clips(window,'pending')
    window.asset_search.setText('蓝车')
    assert window._selected_clip_ids() <= {clips[1].id}


def test_switching_materials_keeps_list_items_and_current_identity(window, source):
    clips=[deepcopy(source),deepcopy(source)]
    clips[1].id=uuid.uuid4().hex
    activate(window,clips)
    items=[window.clip_list.item(i) for i in range(2)]
    window._activate_clip(clips[1].id)
    assert window.active_clip_id==clips[1].id
    assert all(window.clip_list.item(i) is items[i] for i in range(2))
    assert window._thumbnail_items[clips[1].id].data(Qt.ItemDataRole.UserRole+1)['active']


def test_import_clears_old_search_so_new_material_is_visible(window, source):
    activate(window,[deepcopy(source)])
    window.asset_search.setText('不存在的素材名')
    assert window.clip_list.item(0).isHidden()
    window._imports_done([{'info':replace(source.info), 'path':source.info.path}])
    assert window.asset_search.text()=='' and window.clip_list.count()==2
    assert not window.clip_list.item(1).isHidden()


def test_empty_material_area_accepts_local_video_drop(window, tmp_path, monkeypatch):
    received=[]
    monkeypatch.setattr(window,'_import_paths',lambda paths:received.extend(paths))
    window._sync_ui()
    assert window.clip_list.isEnabled() and window.clip_list.count()==0
    path=tmp_path/'待导入.MOV';path.write_bytes(b'local test')
    mime=QMimeData();mime.setUrls([QUrl.fromLocalFile(str(path)),QUrl('https://example.com/video.mp4')])
    enter=QDragEnterEvent(QPoint(20,20),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(window.clip_list.viewport(),enter)
    assert enter.isAccepted()
    drop=QDropEvent(QPointF(20,20),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(window.clip_list.viewport(),drop)
    assert drop.isAccepted() and [Path(value) for value in received]==[path]
