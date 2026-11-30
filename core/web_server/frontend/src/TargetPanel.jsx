import React, { useContext, useState } from "react";
import { useParams } from "react-router-dom";
import { Box, Divider, Paper, Tab, Tabs, ToggleButton, ToggleButtonGroup, Typography } from "@mui/material";

import StackThumbnail from "./StackThumbnail.jsx";
import DecisionBadge from "./DecisionBadge.jsx";
import ConcernsBadge from "./ConcernsBadge.jsx";
import AstroFlowContext from './AstroFlowContext.jsx';
import { PipelineSection } from './MosaicDashboard.jsx';
import WorkflowGraph from './WorkflowGraph.jsx';
import darkTheme from './theme.js';
import { useFinishes } from './useVersions.js';
import { buildUrl, buildApiUrl } from './urls.js';


// A target is shown one PIPELINE at a time: each section lists the stacked
// masters that pipeline made (opening the stack viewer in that pipeline, so
// the stack page never guesses which pipeline's master to show) and the
// finishes applied to its outputs. Two pipelines (say WBPP and Siril
// stacking) are two sections on one page.
export default function TargetPanel() {
	const { stacks, targets, isQuarantined, computeGraphStatus } = useContext(AstroFlowContext);
	const params = useParams();
	const target = targets[params.target_id];

	const hierarchy = [];
	if (params.mosaic_id) hierarchy.push({ type: 'mosaic', id: params.mosaic_id });
	hierarchy.push({ type: 'target', id: params.target_id });

	const finishes = useFinishes("target", params.target_id, computeGraphStatus);
	const pipelines = finishes?.pipelines || [];
	const [tabIndex, setTabIndex] = useState(0);

	// The workflow graph is one pipeline's, and this page spans every
	// pipeline that processed the target, so the Graph tab picks one: the
	// preferred pipeline first, then whichever the user chooses. The graph
	// itself is the target's slice of its mosaic's (or its own) graph.
	const [chosenPipeline, setChosenPipeline] = useState(null);
	const graphPipeline = pipelines.some((p) => p.name === chosenPipeline)
		? chosenPipeline
		: (finishes?.default?.pipeline ?? pipelines[0]?.name);
	const graphUrl = graphPipeline
		? `${buildApiUrl('/api/workflow_graph', hierarchy, null)}/${encodeURIComponent(graphPipeline)}`
		: null;

	const badges = (stack_id) => (
		<>
			<DecisionBadge objectType="stack" objectId={stack_id} />
			<ConcernsBadge objectType="stack" objectId={stack_id} />
		</>
	);

	return (
		<Paper
			elevation={2}
			sx={{
				borderRadius: 0,
				borderTop: "1px solid",
				borderColor: "divider",
				display: "flex",
				flexDirection: "column",
				flex: 1,
				minHeight: 0,
				opacity: isQuarantined("target", params.target_id) ? 0.5 : 1,
			}}
		>
			<Box sx={{ backgroundColor: "rgba(255,255,255,0.05)", px: 2 }}>
				<Tabs
					value={tabIndex}
					onChange={(_e, newIndex) => setTabIndex(newIndex)}
					indicatorColor="primary"
					textColor="primary"
					variant="scrollable"
					scrollButtons="auto"
				>
					<Tab label="Results" />
					{graphUrl && <Tab label="Graph" />}
				</Tabs>
			</Box>
			<Divider />
			<Box sx={{ flex: 1, minHeight: 0, position: "relative" }}>
			<Box hidden={tabIndex !== 0} sx={{ position: "absolute", inset: 0, overflow: "auto", px: "2em", py: "1em" }}>
				{pipelines.map((p) => (
					<PipelineSection
						key={p.name}
						objectType="target"
						objectId={params.target_id}
						hierarchy={hierarchy}
						pipeline={p}
						masterBadges={badges}
					/>
				))}
				{finishes && pipelines.length === 0 && (
					// Nothing has processed it yet: say so, and keep its stacks
					// reachable (their pages open in their own default view).
					<>
						<Typography sx={{ color: 'text.secondary', mb: 2 }}>
							No pipeline has processed this target yet. Add it to the cart to stack it.
						</Typography>
						<Box sx={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "1em" }}>
							{target?.stack_ids?.map((stack_id) => (
								<StackThumbnail
									key={stack_id}
									stacks={stacks}
									stack_id={stack_id}
									handleClick={() => window.open(buildUrl({
										hierarchy: [...hierarchy, { type: 'stack', id: stack_id }] }), '_blank')}
								>
									{badges(stack_id)}
								</StackThumbnail>
							))}
						</Box>
					</>
				)}
			</Box>
			{graphUrl && (
				<Box hidden={tabIndex !== 1} sx={{ position: "absolute", inset: 0, overflow: "auto", p: 3 }}>
					{pipelines.length > 1 && (
						<ToggleButtonGroup
							size="small"
							exclusive
							value={graphPipeline}
							onChange={(_e, name) => name && setChosenPipeline(name)}
							sx={{ mb: 2, flexWrap: "wrap" }}
						>
							{pipelines.map((p) => (
								<ToggleButton key={p.name} value={p.name} sx={{ textTransform: "none" }}>{p.name}</ToggleButton>
							))}
						</ToggleButtonGroup>
					)}
					<WorkflowGraph theme={darkTheme} url={graphUrl} />
				</Box>
			)}
			</Box>
		</Paper>
	);
}
