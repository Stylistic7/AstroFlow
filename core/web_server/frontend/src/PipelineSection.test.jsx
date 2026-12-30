import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { PipelineSection } from './MosaicDashboard.jsx';

jest.mock('./StackThumbnail.jsx', () => (props) => require('react').createElement('div', null, `master ${props.stack_id}`));
jest.mock('./DiscardResultsDialog.jsx', () => () => null);

const H = { name: 'H', role: 'H', status: 'live', mtime: 1, inputs: [] };
const master = (id) => ({ stack_id: id, filter: 'H', finish: 'H', status: 'live', mtime: 1 });

beforeEach(() => window.localStorage.clear());

const mount = (pipeline) => render(
    <MemoryRouter><PipelineSection objectType="target" objectId="t" pipeline={pipeline} /></MemoryRouter>);

test('a pipeline with finishes for this page opens, with its Discard button', () => {
    mount({ name: 'P', finishes: [H], masters: [master('s1')] });
    expect(screen.getByText('master s1')).toBeTruthy();
    expect(screen.getByText('Discard results…')).toBeTruthy();
    expect(screen.getByLabelText('Collapse')).toBeTruthy();
});

test('a pipeline that only stacked the frames starts collapsed behind a summary, with nothing to discard', () => {
    mount({ name: 'All-Sky Image', finishes: [], masters: [master('s1'), master('s2')] });
    expect(screen.queryByText('master s1')).toBeNull();
    expect(screen.getByText('2 stacked masters')).toBeTruthy();
    expect(screen.queryByText('Discard results…')).toBeNull();
    fireEvent.click(screen.getByLabelText('Expand'));
    expect(screen.getByText('master s1')).toBeTruthy();
    expect(window.localStorage.getItem('pipelineSection:target:All-Sky Image')).toBe('open');
});

test("the viewer's last choice outranks the default", () => {
    window.localStorage.setItem('pipelineSection:target:P', 'closed');
    mount({ name: 'P', finishes: [H], masters: [master('s1')] });
    expect(screen.queryByText('master s1')).toBeNull();
    expect(screen.getByText('1 stacked master · 1 finish')).toBeTruthy();
});

test('a pipeline the object is carted under is there before anything is built, with its graph', () => {
    mount({ name: 'Quick Look', carted: true, finishes: [] });
    expect(screen.getByText('In the cart, not yet built. Its steps appear in the graph as the pass reaches them.')).toBeTruthy();
    expect(screen.getByText('Graph').closest('a').getAttribute('href')).toBe('/target/t/Quick%20Look/Image?view=graph');
    expect(screen.queryByText('Discard results…')).toBeNull();
});
