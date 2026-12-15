from copy import deepcopy
from dataclasses import replace
import uuid

from PySide6.QtWidgets import QApplication
from lockframe.ad_workspace import _filter_clips
from lockframe.batch_export import prepare_exports
from lockframe.review_workbench import ReviewWorkbench
from lockframe.v072_check import activate
from test_workflow_v9 import source, window


def test_visible_pause_guidance_and_output_information(window, source):
    activate(window, [deepcopy(source)])
    window._seek(window.track.start)
    context = dict(result=window.track, frame=window.frame_index, reason='lost', corrected=False)
    window._paused_tracking = context
    window._show_current()
    window._sync_ui()
    QApplication.processEvents()
    assert window.preview_note.isVisible()
    assert '真实跟丢' in window.preview_note.text() and '重新框选' in window.preview_note.text()
    assert not window.continue_button.isEnabled()
    context.update(reason='review')
    window._show_current()
    assert '疑似漂移' in window.preview_note.text() and '确认并继续' in window.preview_note.text()
    context.update(corrected=True)
    window._show_current()
    assert '修正已记录' in window.preview_note.text()
    window._paused_tracking = None
    window._rebuild_plan()
    window._retime_sync()
    QApplication.processEvents()
    assert window.output_summary.text() == window.audio_policy_label.text()
    assert '上限' in window.crop_label.text() and '受限' in window.crop_label.text()
    assert window.width() == 1160  # long help text does not expand the compact window


def test_review_filter_updates_one_row_and_review_mark(window, source):
    first, second = deepcopy(source), deepcopy(source)
    second.id = uuid.uuid4().hex
    second.track.performance['quality'] = {'low_confidence': [second.start + 2]}
    activate(window, [first, second])
    first_item = window._thumbnail_items[first.id]
    second_item = window._thumbnail_items[second.id]
    _filter_clips(window, 'review')
    assert first_item.isHidden() and not second_item.isHidden()
    second.status = '跟踪中'
    window._refresh_clip_row(second.id)
    assert window._thumbnail_items[first.id] is first_item
    assert window._thumbnail_items[second.id] is second_item
    assert '跟踪中' in second_item.text()
    second.status = ''
    dialog = ReviewWorkbench(window)
    dialog.scope.setCurrentIndex(dialog.scope.findData(second.id))
    assert dialog.selected().kind == '低匹配质量'
    dialog.set_checked(True)
    assert second_item.isHidden()
    dialog.close()


def test_stale_tracking_parameters_are_not_marked_finished(window, source):
    clip = deepcopy(source)
    activate(window, [clip])
    clip.settings.tracking_mode = 'precision' if clip.track.tracking_mode != 'precision' else 'normal'
    assert not clip.result_current
    assert '待重跟踪' in clip.summary
    _filter_clips(window, 'done')
    assert window._thumbnail_items[clip.id].isHidden()


def test_lost_clip_stays_in_review_filter(window, source):
    clip = deepcopy(source)
    clip.track.states[1] = 'lost'
    activate(window, [clip])
    _filter_clips(window, 'review')
    assert not window._thumbnail_items[clip.id].isHidden()


def test_skipped_exports_do_not_copy_invalid_results(source, tmp_path):
    valid = deepcopy(source)
    skipped = replace(deepcopy(source), track=None)
    tasks = prepare_exports([valid, skipped], tmp_path)
    assert tasks[0].snapshot and not tasks[0].reason
    assert tasks[1].reason == '尚未跟踪' and tasks[1].snapshot == b''
