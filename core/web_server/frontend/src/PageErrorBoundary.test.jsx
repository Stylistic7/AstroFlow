import { render, screen } from '@testing-library/react';
import PageErrorBoundary from './PageErrorBoundary.jsx';

function Throws() {
    throw new TypeError('seedValues is not a function');
}

test('a page that throws shows what threw instead of unmounting everything', () => {
    const quiet = jest.spyOn(console, 'error').mockImplementation(() => {});
    render(
        <PageErrorBoundary>
            <Throws />
        </PageErrorBoundary>,
    );
    expect(screen.getByText('This page failed to render')).toBeInTheDocument();
    expect(screen.getByText('seedValues is not a function')).toBeInTheDocument();
    quiet.mockRestore();
});

test('a page that renders is left alone', () => {
    render(<PageErrorBoundary><div>the page</div></PageErrorBoundary>);
    expect(screen.getByText('the page')).toBeInTheDocument();
});
